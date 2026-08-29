import boto3
from server.src.dto.request.attachment import Attachment


class S3Client:
    """S3 client for uploading media artifacts.

    This handles all types of media artifacts, including images, audio, and csv files on S3.
    """

    def __init__(self, bucket_name: str, region_name: str):
        self._bucket_name = bucket_name
        self._region_name = region_name
        self._s3_client = boto3.client('s3', region_name=region_name)

    def upload_media_artifact(self, media_artifact: Attachment, key: str) -> None:
        r"""Upload a media artifact to S3.

        Args:
            media_artifact: The media artifact to upload.
            key: The key to upload the media artifact to.

        Returns:
            The URL of the uploaded media artifact.
        """
        self._s3_client.put_object(
            Bucket=self._bucket_name,
            Key=key,
            Body=media_artifact.data,
            ContentType=media_artifact.content_type,
        )

    def presigned_get_url(self, key: str, expires_in: int = 3600) -> str:
        return self._s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': self._bucket_name, 'Key': key},
            ExpiresIn=expires_in,
        )
