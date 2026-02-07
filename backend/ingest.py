from pymongo import MongoClient
import json

client = MongoClient("mongodb://localhost:27017")
db = client["knowledge_base"]
collection = db["articles"]

with open("../data/kb_articles.json") as f:
    data = json.load(f)
    collection.insert_many(data)

print("Articles stored in MongoDB")