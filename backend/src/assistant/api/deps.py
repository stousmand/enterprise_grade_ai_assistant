"""Dependencies shared by the routes."""

from typing import Annotated

from fastapi import Depends, Request

from assistant.config import Settings


def app_settings(request: Request) -> Settings:
    """The settings `create_app` was built with."""
    return request.app.state.settings


AppSettings = Annotated[Settings, Depends(app_settings)]
