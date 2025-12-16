"""
Main Entry Point - Chest X-ray Disease Detection System
Run the web application

Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# Run the Flask app
from web.app import app

if __name__ == '__main__':
    print("\n" + "="*60)
    print("CHEST X-RAY DISEASE DETECTION SYSTEM")
    print("Authors: Ibrahim Zahid, Sohaib Ahmad, Muhammad Nouman")
    print("="*60 + "\n")
    
    from src.utils.config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG
    
    print(f"Starting server on http://{FLASK_HOST}:{FLASK_PORT}")
    print(f"Press Ctrl+C to stop\n")
    
    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG
    )
