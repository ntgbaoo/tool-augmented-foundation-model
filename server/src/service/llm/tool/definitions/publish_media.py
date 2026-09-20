import asyncio
import logging
from typing import Any, List, Type

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.types import Command
from pydantic import BaseModel, Field
from server.src.dto.request.media import Media
from server.src.service.llm.tool.definitions.base import (
    BaseToolDefinition,
    RuntimeAwareToolInput,
    ToolExecutionRuntime,
)
from server.src.service.media_artifacts.s3 import S3Client


class PublishMediaForDisplayToolInput(RuntimeAwareToolInput):
    r"""Input schema for the publish-media-for-display tool.

    Args:
        media_ids (List[str]): Runtime media IDs to upload and expose via
            presigned URLs.
    """

    media_ids: List[str] = Field(
        description='List of media ids that are available in runtime media repository.'
    )


class PublishMediaForDisplayToolOutput(BaseModel):
    r"""Structured tool output containing user-facing display URLs.

    Args:
        published_media_urls (List[str]): Presigned S3 GET URLs for successfully
            published media artifacts.
    """

    published_media_urls: List[str] = Field(
        description='public urls that are accessible to users.'
    )


class PublishMediaForDisplayTool(BaseToolDefinition):
    r"""Publish runtime media to S3 and return presigned URLs for user display.

    Uploads artifacts from the runtime media repository under a request-scoped S3
    prefix and returns presigned GET URLs for the orchestrator to embed in
    user-facing Markdown responses.

    Args:
        s3_client (S3Client): Client used to upload media and generate presigned URLs.
        published_media_s3_prefix (str): S3 key prefix for published display objects.
    """

    name: str = 'publish_media_for_display'
    description: str = """
        Call when the user should view image(s) from the runtime media repository.
        Uploads the media and returns presigned display URLs.
    """

    args_schema: Type[BaseModel] = PublishMediaForDisplayToolInput

    s3_client: S3Client = Field(
        description='s3 client for handling publising media artifacts'
    )
    published_media_s3_prefix: str = Field(
        description='prefix key for published media on S3'
    )

    def _publish_media(self, media: Media, request_id: str, media_id: str) -> str:
        key = f'{self.published_media_s3_prefix}/{request_id}/{media_id}'
        self.s3_client.upload_media_artifact(media, key)
        return self.s3_client.presigned_get_url(key)

    def execute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Run the publish tool synchronously by delegating to the async path.

        Returns:
            Command: State update with published URLs and a tool message for the agent.
        """
        return asyncio.run(self.aexecute(runtime, **kwargs))

    async def aexecute(self, runtime: ToolExecutionRuntime, **kwargs: Any) -> Command:
        r"""Upload runtime media to S3 and return presigned display URLs.

        Validates media IDs, uploads each artifact in parallel, and builds a tool
        message containing Markdown links for successful uploads. Partial failures
        are reported without aborting the whole batch.

        Returns:
            Command: State update with ``published_media_urls`` and tool message
                content.

        Raises:
            ToolException: If ``media_ids`` is empty or a media ID is missing from
                the runtime repository.
        """
        logging.info(f'{self.__class__.__name__} executing with input: {kwargs}')
        input = PublishMediaForDisplayToolInput.model_validate(kwargs)
        if not input.media_ids:
            logging.warning(
                f'{self.__class__.__name__} Caller provided no media_ids to publish.'
            )
            raise ToolException(
                'No media_ids provided. Pass at least one runtime media id to publish.'
            )

        media_repository = runtime.context.media_repository
        runtime_media_list = []
        for media_id in input.media_ids:
            runtime_media = media_repository.get_media_artifact(media_id)
            if runtime_media is None:
                logging.warning(
                    f'{self.__class__.__name__} Caller provided media id {media_id} '
                    'but it was not found in media repository.'
                )
                raise ToolException(
                    f'{media_id} does NOT exist in runtime media repository.'
                    f'Please select media id from {media_repository.get_media_ids()}'
                )
            runtime_media_list.append(runtime_media)

        logging.info(
            f'{self.__class__.__name__} Starting publish for media ids {input.media_ids} '
            f'under request {runtime.context.prompt_request_id}.'
        )
        request_id = runtime.context.prompt_request_id
        results = await asyncio.gather(
            *(
                asyncio.to_thread(self._publish_media, media, request_id, media_id)
                for media_id, media in zip(input.media_ids, runtime_media_list)
            ),
            return_exceptions=True,
        )

        published_urls = []
        lines = ['Publish media results:']
        for media_id, result in zip(input.media_ids, results, strict=True):
            if isinstance(result, BaseException):
                logging.warning(
                    f'{self.__class__.__name__} Failed to publish media id {media_id}: '
                    f'{result!r}'
                )
                lines.append(f'- {media_id}: failed — retry or skip.')
            else:
                published_urls.append(result)
                lines.append(f'- [{media_id}]({result})')
        response = '\n'.join(lines)

        return Command(
            update={
                'published_media_urls': published_urls,
                'messages': [
                    ToolMessage(
                        content=response,
                        tool_call_id=runtime.tool_call_id,
                        artifact=PublishMediaForDisplayToolOutput(
                            published_media_urls=published_urls
                        ),
                    )
                ],
            }
        )
