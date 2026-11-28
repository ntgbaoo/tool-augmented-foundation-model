#!/usr/bin/env bash
# One-time setup: serve WEB_BUCKET as a public S3 static website.
set -euo pipefail

WEB_BUCKET="${WEB_BUCKET:?WEB_BUCKET is required}"
AWS_REGION="${AWS_REGION:-us-east-1}"

aws s3api put-public-access-block \
  --bucket "${WEB_BUCKET}" \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=false,RestrictPublicBuckets=false

aws s3api put-bucket-policy \
  --bucket "${WEB_BUCKET}" \
  --policy "{
    \"Version\": \"2012-10-17\",
    \"Statement\": [{
      \"Sid\": \"PublicReadWebsite\",
      \"Effect\": \"Allow\",
      \"Principal\": \"*\",
      \"Action\": \"s3:GetObject\",
      \"Resource\": \"arn:aws:s3:::${WEB_BUCKET}/*\"
    }]
  }"

aws s3api put-bucket-website \
  --bucket "${WEB_BUCKET}" \
  --website-configuration '{"IndexDocument":{"Suffix":"index.html"}}'

echo "Website endpoint: http://${WEB_BUCKET}.s3-website-${AWS_REGION}.amazonaws.com"
