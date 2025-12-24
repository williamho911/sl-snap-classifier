from functools import partial

from fastapi import Depends

from app.controllers import AuthController, TaskController, UserController
from app.models import Task, User, Comment, Dataset, ColumnMapping
from app.repositories import TaskRepository, UserRepository, CommentRepository, DatasetRepository, ColumnMappingRepository
from core.database import get_session


class Factory:
    """
    This is the factory container that will instantiate all the controllers and
    repositories which can be accessed by the rest of the application.
    """

    # Repositories
    task_repository = partial(TaskRepository, Task)
    user_repository = partial(UserRepository, User)
    comment_repository = partial(CommentRepository, Comment)
    dataset_repository = partial(DatasetRepository, Dataset)
    column_mapping_repository = partial(ColumnMappingRepository, ColumnMapping)

    def get_user_controller(self, db_session=Depends(get_session)):
        return UserController(
            user_repository=self.user_repository(db_session=db_session)
        )

    def get_task_controller(self, db_session=Depends(get_session)):
        return TaskController(
            task_repository=self.task_repository(db_session=db_session)
        )

    def get_auth_controller(self, db_session=Depends(get_session)):
        return AuthController(
            user_repository=self.user_repository(db_session=db_session),
        )

    def get_comment_repository(self, db_session=Depends(get_session)):
        return self.comment_repository(db_session=db_session)

    def get_dataset_repository(self, db_session=Depends(get_session)):
        return self.dataset_repository(db_session=db_session)

    def get_column_mapping_repository(self, db_session=Depends(get_session)):
        return self.column_mapping_repository(db_session=db_session)
