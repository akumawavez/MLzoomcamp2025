# Dockerfile for AWS Lambda container image
# Lambda supports container images up to 10GB

FROM public.ecr.aws/lambda/python:3.12

# Set working directory
WORKDIR ${LAMBDA_TASK_ROOT}

# Install system dependencies
RUN yum update -y && \
    yum install -y gcc g++ && \
    yum clean all

# Copy requirements
COPY requirements.txt ${LAMBDA_TASK_ROOT}/

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir boto3

# Copy application code
COPY deployment/serverless/lambda_handler.py ${LAMBDA_TASK_ROOT}/
COPY api/ ${LAMBDA_TASK_ROOT}/api/
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Copy models (or download from S3 at runtime)
# For Lambda, models should be downloaded from S3 to /tmp
# Models directory is included for local testing
COPY models/ ${LAMBDA_TASK_ROOT}/models/

# Set Lambda handler
CMD ["deployment/serverless/lambda_handler.lambda_handler"]
