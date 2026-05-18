print("Step 1: Importing flask...")
from flask import Flask, render_template, request, jsonify
print("Flask OK")

print("Step 2: Importing os...")
import os
print("os OK")

print("Step 3: Importing pandas...")
import pandas as pd
print("pandas OK")

print("Step 4: Importing model...")
from model import SentimentSVM
print("model OK - SentimentSVM class imported")

print("Step 5: Importing io, base64...")
import io
import base64
print("io, base64 OK")

print("Step 6: Importing wordcloud...")
from wordcloud import WordCloud
print("wordcloud OK")

print("Step 7: Importing matplotlib...")
import matplotlib.pyplot as plt
print("matplotlib OK")

print("\nAll imports successful! Creating Flask app...")
app = Flask(__name__)
print("Flask app created successfully!")
