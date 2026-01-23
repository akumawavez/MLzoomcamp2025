# Phase 7: Cloud Deployment (Serverless) - Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the Container Dwell-Time Predictor to AWS Lambda using the Serverless Framework.

## Prerequisites

1. **AWS Account** with appropriate permissions
2. **AWS CLI** installed and configured
   ```bash
   aws configure
   ```
3. **Serverless Framework** installed
   ```bash
   npm install -g serverless
   ```
4. **Docker** (for container-based deployment)
5. **Python 3.12** (for local testing)

## Architecture

```
API Gateway → Lambda Function → S3 (Models)
                ↓
         Predictions API
```

## Step 1: Prepare AWS Resources

### 1.1 Create S3 Bucket for Models

```bash
# Create S3 bucket
aws s3 mb s3://container-dwell-models --region us-east-1

# Upload model files
aws s3 cp models/best_model.joblib s3://container-dwell-models/models/best_model.joblib
aws s3 cp models/feature_names.joblib s3://container-dwell-models/models/feature_names.joblib
```

### 1.2 Configure IAM Permissions

The Lambda function needs:
- S3 read access to the models bucket
- CloudWatch Logs write access (automatic)

## Step 2: Install Dependencies

```bash
# Install Serverless Framework
npm install -g serverless

# Install AWS plugins (if needed)
serverless plugin install -n serverless-python-requirements
```

## Step 3: Configure Environment Variables

Create `.env` file or set environment variables:

```bash
export MODEL_BUCKET=container-dwell-models
export AWS_REGION=us-east-1
export AWS_PROFILE=your-profile
```

Or update `serverless.yml`:

```yaml
custom:
  modelBucket: your-bucket-name
```

## Step 4: Deploy to AWS Lambda

### Option A: Using Serverless Framework (Recommended)

```bash
# Deploy to dev stage
serverless deploy --stage dev

# Deploy to production
serverless deploy --stage prod
```

### Option B: Using Docker Container

```bash
# Build Docker image
docker build -t container-dwell-lambda:latest -f deployment/serverless/Dockerfile .

# Tag for ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
docker tag container-dwell-lambda:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/container-dwell-lambda:latest

# Push to ECR
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/container-dwell-lambda:latest

# Create Lambda function with container image
aws lambda create-function \
  --function-name container-dwell-predictor \
  --package-type Image \
  --code ImageUri=<account-id>.dkr.ecr.us-east-1.amazonaws.com/container-dwell-lambda:latest \
  --role arn:aws:iam::<account-id>:role/lambda-execution-role \
  --timeout 30 \
  --memory-size 2048
```

## Step 5: Configure API Gateway

The Serverless Framework automatically creates API Gateway endpoints. After deployment, you'll receive:

```
endpoints:
  ANY - https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/{proxy+}
  ANY - https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/
```

## Step 6: Test the Deployment

### Health Check

```bash
curl https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/health
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "lambda"
}
```

### Single Prediction

```bash
curl -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/predict \
  -H "Content-Type: application/json" \
  -d '{
    "case_id": "TEST-001",
    "events": [
      {
        "activity": "BAPLIE",
        "timestamp": "2021-06-27T11:09:00",
        "position": "EDI BAPLIE"
      },
      {
        "activity": "VESSEL_ATB",
        "timestamp": "2021-06-28T20:00:00",
        "position": "Dock spv"
      }
    ]
  }'
```

Expected response:
```json
{
  "dwell_time_prediction": 5.2,
  "dwell_time_hours": 124.8,
  "risk_of_long_stay": false,
  "risk_probability": 0.15,
  "confidence": "high"
}
```

### Batch Prediction

```bash
curl -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/predict \
  -H "Content-Type: application/json" \
  -d '{
    "containers": [
      {
        "case_id": "TEST-001",
        "events": [...]
      },
      {
        "case_id": "TEST-002",
        "events": [...]
      }
    ]
  }'
```

## Step 7: Monitor and Logs

### View Logs

```bash
# Using AWS CLI
aws logs tail /aws/lambda/container-dwell-predictor-dev-predict --follow

# Using Serverless Framework
serverless logs -f predict --tail
```

### Monitor Metrics

- AWS CloudWatch Dashboard
- Lambda function metrics:
  - Invocations
  - Duration
  - Errors
  - Throttles
  - Memory usage

## Step 8: Update Deployment

### Update Code

```bash
# Make changes to code
# Then redeploy
serverless deploy --stage dev
```

### Update Models

```bash
# Upload new models to S3
aws s3 cp models/best_model.joblib s3://container-dwell-models/models/best_model.joblib

# Restart Lambda (models are cached, so you may need to update function)
aws lambda update-function-code \
  --function-name container-dwell-predictor-dev-predict \
  --image-uri <new-image-uri>
```

## Alternative: Azure Functions Deployment

### Prerequisites

```bash
# Install Azure Functions Core Tools
npm install -g azure-functions-core-tools@4

# Install Azure CLI
# https://docs.microsoft.com/en-us/cli/azure/install-azure-cli
```

### Deploy to Azure

```bash
# Login to Azure
az login

# Create resource group
az group create --name container-dwell-rg --location eastus

# Create storage account
az storage account create \
  --name containerdwellstorage \
  --resource-group container-dwell-rg \
  --location eastus \
  --sku Standard_LRS

# Create function app
az functionapp create \
  --resource-group container-dwell-rg \
  --consumption-plan-location eastus \
  --runtime python \
  --runtime-version 3.12 \
  --functions-version 4 \
  --name container-dwell-predictor \
  --storage-account containerdwellstorage

# Deploy function
func azure functionapp publish container-dwell-predictor
```

## Cost Estimation

### AWS Lambda Pricing (as of 2024)

- **Free Tier**: 1M requests/month, 400,000 GB-seconds
- **Pay-as-you-go**: 
  - $0.20 per 1M requests
  - $0.0000166667 per GB-second

**Example**:
- 100K requests/month
- 2GB memory
- 2 seconds average duration
- Cost: ~$0.20 + (100K * 2GB * 2s * $0.0000166667) ≈ $6.67/month

### S3 Storage

- First 50 TB: $0.023 per GB/month
- Model files: ~100 MB
- Cost: ~$0.002/month

## Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Check S3 bucket permissions
   - Verify model files exist in S3
   - Check Lambda execution role

2. **Timeout Errors**
   - Increase Lambda timeout (max 15 minutes)
   - Optimize model loading (use /tmp for caching)

3. **Memory Errors**
   - Increase Lambda memory (up to 10GB)
   - Check model size

4. **Cold Start Issues**
   - Use Lambda provisioned concurrency
   - Consider container image deployment

## Security Best Practices

1. **IAM Roles**: Use least privilege principle
2. **VPC**: Deploy Lambda in VPC if needed
3. **Secrets**: Use AWS Secrets Manager for sensitive data
4. **Encryption**: Enable encryption at rest for S3
5. **API Keys**: Use API Gateway API keys for rate limiting

## Production Checklist

- [ ] Models uploaded to S3
- [ ] IAM roles configured
- [ ] Environment variables set
- [ ] API Gateway configured
- [ ] CORS configured
- [ ] Monitoring enabled
- [ ] Alarms configured
- [ ] Backup strategy in place
- [ ] Documentation updated
- [ ] Testing completed

## Next Steps

After deployment:
1. Set up monitoring and alerts
2. Configure auto-scaling
3. Set up CI/CD pipeline
4. Document API endpoints
5. Create API documentation (OpenAPI/Swagger)

## Support

For issues or questions:
- Check CloudWatch Logs
- Review Lambda function metrics
- Consult AWS Lambda documentation
- Check Serverless Framework documentation
