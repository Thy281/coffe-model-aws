# %%

import os
import boto3
import pandas as pd
from pathlib import Path
from io import BytesIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data"
INPUT_PATH_BRONZE = DATA_PATH / "bronze"
INPUT_PATH_SILVER = DATA_PATH / "silver"
INPUT_PATH_GOLD = DATA_PATH / "gold"
S3_BUCKET = os.getenv("S3_BUCKET", "coffe-bucket-s3")
S3_KEY = os.getenv("S3_KEY", "gold/ABT.parquet")
AWS_REGION = "us-east-1"
AWS_PROFILE = os.getenv("AWS_PROFILE", "coffe-model-aws")
AWS_SESSION = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
DATA_SOURCE = os.getenv("DATA_SOURCE", "local")

def load_data():
    if DATA_SOURCE == "s3":
        if not S3_BUCKET:
            raise ValueError("Defina S3_BUCKET para ler os dados do S3.")

        s3_client = AWS_SESSION.client("s3")
        response = s3_client.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
        df = pd.read_parquet(BytesIO(response["Body"].read()))
    elif DATA_SOURCE == "local":
        df = pd.read_parquet(INPUT_PATH_GOLD / "ABT.parquet")
    else:
        raise ValueError("DATA_SOURCE deve ser 'local' ou 's3'.")

    print("Dimensoes:", df.shape)
    
    return df

def _upload_layer(layer, layer_path):
    if not S3_BUCKET:
        raise ValueError("Defina S3_BUCKET com o nome do bucket de destino.")

    files = sorted(path for path in layer_path.rglob("*") if path.is_file())
    if not files:
        print(f"{layer}: sem arquivos locais; nenhum envio realizado.")
        return []

    s3_client = AWS_SESSION.client("s3")
    uploaded = []
    for file_path in files:
        key = f"{layer}/{file_path.relative_to(layer_path).as_posix()}"
        s3_client.upload_file(str(file_path), S3_BUCKET, key)
        uploaded.append(f"s3://{S3_BUCKET}/{key}")

    return uploaded

def upload_bronze():
    return _upload_layer("bronze", INPUT_PATH_BRONZE)

def upload_silver():
    return _upload_layer("silver", INPUT_PATH_SILVER)

def upload_gold():
    return _upload_layer("gold", INPUT_PATH_GOLD)

if __name__ == "__main__":
    for upload in (upload_bronze, upload_silver, upload_gold):
        uploaded = upload()
        for uri in uploaded:
            print(f"Enviado: {uri}")

# %%
