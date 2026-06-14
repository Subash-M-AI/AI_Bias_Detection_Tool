import os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "ai_ethics_platform"

class Database:
    client: AsyncIOMotorClient = None
    db = None

    @classmethod
    async def connect_db(cls):
        cls.client = AsyncIOMotorClient(MONGO_URI)
        cls.db = cls.client[DB_NAME]
        print(f"Connected to MongoDB at {MONGO_URI}")

    @classmethod
    async def close_db(cls):
        if cls.client:
            cls.client.close()

    @classmethod
    async def save_analysis(cls, data: dict):
        if cls.db is not None:
            # PyMongo adds an ObjectId to the inserted document in place.
            # Store a copy so the API response remains JSON-serializable.
            await cls.db.history.insert_one(dict(data))

    @classmethod
    async def get_history(cls, limit=20):
        if cls.db is not None:
            cursor = cls.db.history.find().sort("_id", -1).limit(limit)
            history = await cursor.to_list(length=limit)
            for item in history:
                item["_id"] = str(item["_id"])
            return history
        return []

db = Database()
