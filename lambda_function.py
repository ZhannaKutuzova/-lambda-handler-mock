import json

def lambda_handler(event, context=None):
    print("Received event:", json.dumps(event, indent=2))
    
    name = event.get("name", "stranger")
    message = f"Hello, {name}! This is a mocked AWS Lambda function."

    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": message
        })
    }

if __name__ == "__main__":
    with open("event.json") as f:
        event = json.load(f)
    response = lambda_handler(event)
    print("Response:", response)
