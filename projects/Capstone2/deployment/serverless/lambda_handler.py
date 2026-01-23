"""
AWS Lambda handler for container dwell-time prediction.

This handler wraps the FastAPI application for serverless deployment.
"""

import json
import os
import sys
from typing import Dict, Any, Optional
import boto3
from pathlib import Path

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'api'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from predict import DwellTimePredictor

# Initialize predictor (loaded once per Lambda container)
predictor: Optional[DwellTimePredictor] = None

# S3 client for model loading
s3_client = boto3.client('s3')

# Environment variables
MODEL_BUCKET = os.environ.get('MODEL_BUCKET', '')
MODEL_KEY = os.environ.get('MODEL_KEY', 'models/best_model.joblib')
FEATURE_NAMES_KEY = os.environ.get('FEATURE_NAMES_KEY', 'models/feature_names.joblib')
LAMBDA_TASK_ROOT = os.environ.get('LAMBDA_TASK_ROOT', '/tmp')


def download_from_s3(bucket: str, key: str, local_path: str):
    """Download file from S3 to local path."""
    try:
        s3_client.download_file(bucket, key, local_path)
        return True
    except Exception as e:
        print(f"Error downloading {key} from S3: {e}")
        return False


def load_predictor():
    """Load predictor, downloading models from S3 if needed."""
    global predictor
    
    if predictor is not None:
        return predictor
    
    try:
        # Check if models are in /tmp (Lambda's writable directory)
        model_path = f"{LAMBDA_TASK_ROOT}/best_model.joblib"
        feature_names_path = f"{LAMBDA_TASK_ROOT}/feature_names.joblib"
        
        # Download from S3 if bucket is configured
        if MODEL_BUCKET:
            if not Path(model_path).exists():
                download_from_s3(MODEL_BUCKET, MODEL_KEY, model_path)
            if not Path(feature_names_path).exists():
                download_from_s3(MODEL_BUCKET, FEATURE_NAMES_KEY, feature_names_path)
        else:
            # Fallback to local models (for testing)
            model_path = "../../models/best_model.joblib"
            feature_names_path = "../../models/feature_names.joblib"
        
        predictor = DwellTimePredictor(
            model_path=model_path,
            feature_names_path=feature_names_path
        )
        print("Predictor loaded successfully")
        return predictor
        
    except Exception as e:
        print(f"Error loading predictor: {e}")
        raise


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    AWS Lambda handler function.
    
    Args:
        event: Lambda event (API Gateway event or direct invocation)
        context: Lambda context
    
    Returns:
        API Gateway response format
    """
    try:
        # Load predictor (cached across invocations)
        pred = load_predictor()
        
        # Parse event
        if 'httpMethod' in event:
            # API Gateway event
            return handle_api_gateway(event, pred)
        else:
            # Direct invocation
            return handle_direct_invocation(event, pred)
            
    except Exception as e:
        print(f"Error in lambda_handler: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e),
                'message': 'Internal server error'
            })
        }


def handle_api_gateway(event: Dict[str, Any], predictor: DwellTimePredictor) -> Dict[str, Any]:
    """Handle API Gateway event."""
    http_method = event.get('httpMethod', 'GET')
    path = event.get('path', '/')
    
    # Health check
    if path == '/health' and http_method == 'GET':
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'status': 'healthy',
                'model_loaded': predictor is not None,
                'service': 'lambda'
            })
        }
    
    # Prediction endpoint
    if path == '/predict' and http_method == 'POST':
        try:
            body = event.get('body', '{}')
            if isinstance(body, str):
                body = json.loads(body)
            
            # Handle single prediction
            if 'case_id' in body and 'events' in body:
                result = predictor.predict_single(
                    case_id=body['case_id'],
                    events=body['events']
                )
                
                return {
                    'statusCode': 200,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps(result)
                }
            
            # Handle batch prediction
            elif 'containers' in body:
                results = []
                for container in body['containers']:
                    result = predictor.predict_single(
                        case_id=container['case_id'],
                        events=container['events']
                    )
                    results.append(result)
                
                return {
                    'statusCode': 200,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps({
                        'total_containers': len(results),
                        'predictions': results
                    })
                }
            else:
                return {
                    'statusCode': 400,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps({
                        'error': 'Invalid request body. Expected case_id/events or containers array.'
                    })
                }
                
        except Exception as e:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'error': str(e)
                })
            }
    
    # Model info endpoint
    if path == '/model/info' and http_method == 'GET':
        info = predictor.get_model_info()
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps(info)
        }
    
    # 404 for unknown paths
    return {
        'statusCode': 404,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*'
        },
        'body': json.dumps({
            'error': 'Not found',
            'path': path
        })
    }


def handle_direct_invocation(event: Dict[str, Any], predictor: DwellTimePredictor) -> Dict[str, Any]:
    """Handle direct Lambda invocation (not via API Gateway)."""
    try:
        # Direct prediction request
        if 'case_id' in event and 'events' in event:
            result = predictor.predict_single(
                case_id=event['case_id'],
                events=event['events']
            )
            return {
                'statusCode': 200,
                'body': json.dumps(result)
            }
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({
                    'error': 'Invalid request. Expected case_id and events.'
                })
            }
    except Exception as e:
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': str(e)
            })
        }
