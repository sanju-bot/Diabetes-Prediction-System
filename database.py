import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get MongoDB connection string from environment
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "disease_prediction_system")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "patient_predictions")

client = MongoClient(MONGODB_URI)

db = client[DB_NAME]

collection = db[COLLECTION_NAME]