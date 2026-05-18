import sys
print("Python executable:", sys.executable)
print("Python version:", sys.version)

try:
    import flask
    print("Flask imported successfully from:", flask.__file__)
except ImportError as e:
    print("Flask import error:", e)

try:
    from flask import Flask
    print("Flask Flask class imported successfully")
except Exception as e:
    print("Error importing Flask class:", e)

print("\nAttempting to run app...")
import app
