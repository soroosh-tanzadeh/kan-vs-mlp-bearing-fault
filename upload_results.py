import os
import boto3
from dotenv import load_dotenv
from pathlib import Path
from tqdm import tqdm


def upload_folder_to_s3(local_folder, bucket_name, s3_folder=""):
    """
    Upload a folder to an S3 bucket

    :param local_folder: Local folder to upload
    :param bucket_name: S3 bucket name
    :param s3_folder: S3 folder path (optional)
    """
    # Initialize S3 client
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )

    # Walk through the local folder
    for root, dirs, files in os.walk(local_folder):
        if len(files) > 0:
            for file in tqdm(files, desc=f"{root}", colour="green"):
                if file.startswith(".") or file.startswith(".py"):
                    continue

                local_path = os.path.join(root, file)

                # Calculate relative path to maintain folder structure
                relative_path = os.path.relpath(local_path, local_folder)
                s3_path = os.path.join(s3_folder, relative_path)

                extra_args = {"ACL": "public-read"}
                if file.lower() == "index.html":
                    extra_args = {
                        "ACL": "public-read",
                        "ContentType": "text/html",
                        "ContentDisposition": "inline",
                    }
                elif file.lower().endswith(".png"):
                    extra_args = {
                        "ACL": "public-read",
                        "ContentType": "image/png",
                        "ContentDisposition": "inline",
                    }
                elif file.lower().endswith(".jpg"):
                    extra_args = {
                        "ACL": "public-read",
                        "ContentType": "image/jpeg",
                        "ContentDisposition": "inline",
                    }
                elif file.lower().endswith(".css"):
                    extra_args = {
                        "ACL": "public-read",
                        "ContentType": "text/css",
                        "ContentDisposition": "inline",
                    }
                elif file.lower().endswith(".json"):
                    extra_args = {
                        "ACL": "public-read",
                        "ContentType": "application/json",
                        "ContentDisposition": "inline",
                    }

                # Replace path separators for S3 (Windows compatibility)
                s3_path = s3_path.replace("\\", "/")
                s3.upload_file(local_path, bucket_name, s3_path, ExtraArgs=extra_args)


if __name__ == "__main__":
    # Load environment variables from .env file
    load_dotenv()

    # Get parameters from environment or user input
    local_folder = "./results/"
    bucket_name = os.getenv("BUCKET_NAME")
    s3_folder = ""

    # Verify folder exists
    if not os.path.isdir(local_folder):
        print(f"Error: Folder '{local_folder}' does not exist.")
        exit(1)

    # Upload the folder
    upload_folder_to_s3(local_folder, bucket_name, s3_folder)
    print("Upload completed!")
