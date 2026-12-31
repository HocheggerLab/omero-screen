"""Module for importing projects into CellView.

This module provides a class for managing the top level project
table.
"""

from typing import Literal, Optional, cast

import duckdb
from loguru import logger
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from cellview.utils.error_classes import DBError, StateError
from cellview.utils.state import CellViewState, CellViewStateCore
from cellview.utils.ui import CellViewUI

JustifyMethod = Literal["default", "left", "center", "right", "full"]


class ProjectManager:
    """Manages project selection and creation operations.

    Attributes:
        db_conn: The DuckDB connection.
        console: The console.
        state: The CellView state.
        ui: The CellView UI.
    """

    def __init__(
        self,
        db_conn: duckdb.DuckDBPyConnection,
        state: Optional[CellViewStateCore] = None,
    ) -> None:
        """Initialize the ProjectManager.

        Args:
            db_conn: The DuckDB connection.
            state: The CellView state instance (optional, falls back to singleton if not provided).
        """
        self.db_conn: duckdb.DuckDBPyConnection = db_conn
        self.console = Console()
        self.logger = logger
        # Support both dependency injection and backward compatibility with singleton
        self.state = (
            state if state is not None else CellViewState.get_instance()
        )
        self.ui = CellViewUI()

    def select_or_create_project(self) -> None:
        """Main method to select an existing project or create a new one.

        This method handles different import modes:
        1. OMERO imports: Always use interactive confirmation (shows detected metadata)
        2. CSV imports: Interactive selection from existing projects or create new
        3. Fallback: Create a new project if no existing projects found

        All OMERO imports are now interactive to ensure users can verify and override
        detected metadata regardless of the --interactive flag setting.

        Raises:
            DBError: If the plate already exists.
            StateError: If the project name is invalid.
        """
        assert self.state.run_id is not None
        self._check_plate_exists(self.state.run_id, self.state.run_column)

        # Optimization: If project_id is already set in state (e.g. from GUI selection),
        # we don't need to select or create it. Populating names for completeness.
        if self.state.project_id:
            if not self.state.project_name:
                self.state.project_name = self._get_project_name_by_id(
                    self.state.project_id
                )
            return

        # Handle OMERO metadata confirmation flow
        if (
            hasattr(self.state, "_omero_import_mode")
            and self.state._omero_import_mode
        ):
            # For OMERO imports, ALWAYS use interactive confirmation
            # This ensures users see and can verify detected metadata
            confirmed_project, confirmed_experiment = (
                self.state.confirm_project_experiment_names()
            )
            self.state.project_name = confirmed_project
            self.state.experiment_name = confirmed_experiment

        if self.state.project_name:
            self.state.project_id = self._parse_projectid_from_name(
                self.state.project_name
            )
        elif projects := self._fetch_existing_projects():
            self._display_projects_table(projects)
            while True:
                try:
                    result = self._handle_project_selection(projects)
                    if result is not None:
                        self.state.project_id = result
                        return
                except StateError:
                    # Continue the loop if there's an invalid selection
                    continue
        else:
            self.console.print(
                "[yellow]No projects found. Please enter a new project name.[/yellow]"
            )
            name = Prompt.ask("[cyan]New project name[/cyan]")
            self.state.project_id = self._create_new_project(name)

    def _parse_projectid_from_name(self, name: str) -> int:
        """Parse the project ID from the project name.

        Args:
            name: The name of the project.

        Returns:
            The ID of the project.
        """
        if result := self.db_conn.execute(
            "SELECT project_id FROM projects WHERE project_name = ?",
            [name],
        ).fetchone():
            self.ui.info(
                f"Attaching data from {self.state.run_label} to project '{name}' with ID {result[0]}"
            )
            return cast(int, result[0])
        self._create_new_project(name)
        return self._parse_projectid_from_name(name)

    def _get_project_name_by_id(self, project_id: int) -> str:
        """Fetch the project name for a given project ID.

        Args:
            project_id: The ID of the project.

        Returns:
            The name of the project.
        """
        try:
            result = self.db_conn.execute(
                "SELECT project_name FROM projects WHERE project_id = ?",
                [project_id],
            ).fetchone()
            if result is None:
                raise DBError(
                    f"Project with ID {project_id} not found in database",
                    context={"project_id": project_id},
                )
            return str(result[0])
        except duckdb.Error as err:
            raise DBError(
                "Failed to fetch project name from database",
                context={"project_id": project_id, "error": str(err)},
            ) from err

    def _create_table(
        self, title: str, columns: list[tuple[str, JustifyMethod]]
    ) -> Table:
        """Create a rich table with consistent formatting.

        Args:
            title: The title of the table.
            columns: The columns of the table.

        Returns:
            The table.
        """
        table = Table(title=title)
        for col_name, justify in columns:
            table.add_column(col_name, justify=justify)
        return table

    def _check_plate_exists(
        self, plate_id: int, column: str = "plate_id"
    ) -> None:
        """Check if a plate (or a Dataset run) exists in the database.

        If it does, display information about where it's stored and raise an error.

        Args:
            plate_id: The ID of the plate (or the Dataset).
            column: ``plate_id``, or ``dataset_id`` for a Dataset run.
        """
        if column not in ("plate_id", "dataset_id"):
            raise ValueError(f"Not a run column: {column}")
        noun = "Dataset" if column == "dataset_id" else "Plate"
        if result := self.db_conn.execute(
            f"""
            SELECT r.{column}, p.project_name, e.experiment_name
            FROM repeats r
            JOIN experiments e ON r.experiment_id = e.experiment_id
            JOIN projects p ON e.project_id = p.project_id
            WHERE r.{column} = ?
            """,  # noqa: S608 - column is one of two names
            [plate_id],
        ).fetchone():
            table = self._create_table(
                f"{noun} Already Exists",
                [
                    (f"{noun} ID", "right"),
                    ("Project", "left"),
                    ("Experiment", "left"),
                ],
            )
            table.add_row(str(result[0]), result[1], result[2])

            self._add_projects_to_table(table)
            raise DBError(
                f"{noun} already exists",
                context={
                    column: plate_id,
                    "project": result[1],
                    "experiment": result[2],
                },
            )

    def _fetch_existing_projects(self) -> list[tuple[int, str, str]]:
        """Fetch all existing projects from the database.

        Returns:
            A list of tuples containing the project ID, name, and description.
        """
        try:
            result = self.db_conn.execute(
                "SELECT project_id, project_name, description FROM projects ORDER BY project_id"
            ).fetchall()
            return cast(list[tuple[int, str, str]], result)
        except duckdb.Error as err:
            raise DBError(
                "Failed to fetch projects from database",
                context={"error": str(err)},
            ) from err

    def _display_projects_table(
        self, projects: list[tuple[int, str, str]]
    ) -> None:
        """Display a table of existing projects.

        Args:
            projects: A list of tuples containing the project ID, name, and description.
        """
        table = self._create_table(
            "Available Projects",
            [
                ("ID", "right"),
                ("Project Name", "left"),
                ("Description", "left"),
            ],
        )

        for project_id, project_name, description in projects:
            table.add_row(str(project_id), project_name, description)

        self._add_projects_to_table(table)

    def _add_projects_to_table(self, table: Table) -> None:
        """Add project data rows to the table.

        Args:
            table: The table to add the project data to.
        """
        self.console.print()
        self.console.print(table)
        self.console.print()

    def _create_new_project(self, name: str) -> int:
        """Create a new project and return its ID.

        Args:
            name: The name of the project.

        Returns:
            The ID of the new project.
        """
        try:
            if existing := self.db_conn.execute(
                "SELECT project_id FROM projects WHERE project_name = ?",
                [name],
            ).fetchone():
                raise DBError(
                    "Project name already exists",
                    context={
                        "project_name": name,
                        "existing_id": existing[0],
                    },
                )

            self.db_conn.execute(
                """
                INSERT INTO projects (project_name)
                VALUES (?)
                """,
                [name],
            )
            result = self.db_conn.execute(
                "SELECT currval('project_id_seq')"
            ).fetchone()
            if result is None:
                raise DBError(
                    "Failed to get ID of newly created project",
                    context={"project_name": name},
                )
            new_id = result[0]
            self.ui.info(f"Created new project '{name}' with ID {new_id}")
            return cast(int, new_id)
        except duckdb.Error as err:
            raise DBError(
                "Failed to create new project",
                context={
                    "project_name": name,
                    "error": str(err),
                },
            ) from err

    def _handle_project_selection(
        self, projects: list[tuple[int, str, str]]
    ) -> Optional[int]:
        """Handle user input for project selection.

        Args:
            projects: A list of tuples containing the project ID, name, and description.

        Returns:
            The ID of the selected project.
        """
        choice = Prompt.ask(
            "[cyan]Enter a project ID to select, or type a new project name to create it[/cyan]"
        )

        try:
            selected_id = int(choice)
            if any(project_id == selected_id for project_id, _, _ in projects):
                return selected_id
            else:
                raise StateError(
                    "Invalid project ID",
                    context={
                        "provided_id": selected_id,
                        "valid_ids": [p[0] for p in projects],
                    },
                )
        except ValueError:
            # User entered a string - check if it matches existing project
            for project_id, project_name, _ in projects:
                if project_name == choice:
                    self.console.print(
                        f"[green]Selected existing project '{project_name}' (ID: {project_id}).[/green]"
                    )
                    return project_id

            return self._create_new_project(choice)


def select_or_create_project(
    db_conn: duckdb.DuckDBPyConnection,
    state: Optional[CellViewStateCore] = None,
) -> None:
    """Function that creates a ProjectManager instance and calls its main method.

    Args:
        db_conn: The DuckDB connection.
        state: The CellView state instance (optional, falls back to singleton if not provided).
    """
    manager = ProjectManager(db_conn, state)
    manager.select_or_create_project()
