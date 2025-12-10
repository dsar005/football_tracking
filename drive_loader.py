"""
Google Drive API integration for loading football match frames.

This module handles:
- Authentication with Google Drive API
- Listing images from a specified Drive folder
- Downloading images locally or processing them in memory
- Supporting both OAuth2 and service account authentication
"""

import os
import io
import json
from typing import List, Tuple, Optional, Union
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from tqdm import tqdm


class DriveLoader:
    """
    Handles Google Drive API integration for loading football match frames.
    
    Supports both OAuth2 (for personal use) and service account authentication.
    """
    
    # Define the scopes for Google Drive API
    SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
    
    # Supported image formats
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    def __init__(self, 
                 credentials_path: str,
                 use_service_account: bool = False,
                 token_path: str = 'token.json'):
        """
        Initialize the DriveLoader.
        
        Args:
            credentials_path: Path to credentials.json (OAuth2) or service account key file
            use_service_account: If True, use service account auth; if False, use OAuth2
            token_path: Path to store OAuth2 token (only used for OAuth2)
        """
        self.credentials_path = credentials_path
        self.use_service_account = use_service_account
        self.token_path = token_path
        self.service = None
        
        # Authenticate and build the service
        self._authenticate()
    
    def _authenticate(self):
        """Authenticate with Google Drive API."""
        creds = None
        
        if self.use_service_account:
            # Service account authentication
            creds = service_account.Credentials.from_service_account_file(
                self.credentials_path, scopes=self.SCOPES)
        else:
            # OAuth2 authentication
            # Check if we have valid credentials
            if os.path.exists(self.token_path):
                creds = Credentials.from_authorized_user_file(self.token_path, self.SCOPES)
            
            # If there are no (valid) credentials available, let the user log in
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self.credentials_path, self.SCOPES)
                    creds = flow.run_local_server(port=0)
                
                # Save the credentials for the next run
                with open(self.token_path, 'w') as token:
                    token.write(creds.to_json())
        
        # Build the service
        self.service = build('drive', 'v3', credentials=creds)
        print(f"✅ Successfully authenticated with Google Drive API")
    
    def list_images_in_folder(self, folder_id: str) -> List[dict]:
        """
        List all image files in a Google Drive folder.
        
        Args:
            folder_id: The Google Drive folder ID
            
        Returns:
            List of dictionaries containing file information
        """
        if not self.service:
            raise RuntimeError("DriveLoader not authenticated")
        
        # Query to find image files in the specified folder
        query = f"'{folder_id}' in parents and mimeType contains 'image/'"
        
        try:
            results = self.service.files().list(
                q=query,
                fields="nextPageToken, files(id, name, size, mimeType)",
                orderBy="name"
            ).execute()
            
            files = results.get('files', [])
            
            # Filter by supported extensions
            image_files = []
            for file in files:
                file_ext = Path(file['name']).suffix.lower()
                if file_ext in self.IMAGE_EXTENSIONS:
                    image_files.append(file)
            
            print(f"📁 Found {len(image_files)} image files in Drive folder")
            return image_files
            
        except Exception as e:
            print(f"❌ Error listing files from Drive folder: {e}")
            return []
    
    def download_file(self, file_id: str, destination_path: str) -> bool:
        """
        Download a file from Google Drive to local storage.
        
        Args:
            file_id: Google Drive file ID
            destination_path: Local path to save the file
            
        Returns:
            True if successful, False otherwise
        """
        if not self.service:
            raise RuntimeError("DriveLoader not authenticated")
        
        try:
            request = self.service.files().get_media(fileId=file_id)
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(destination_path), exist_ok=True)
            
            with io.FileIO(destination_path, 'wb') as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while done is False:
                    status, done = downloader.next_chunk()
            
            return True
            
        except Exception as e:
            print(f"❌ Error downloading file {file_id}: {e}")
            return False
    
    def download_images_from_folder(self, 
                                   folder_id: str, 
                                   destination_folder: str = "frames",
                                   max_images: Optional[int] = None) -> List[str]:
        """
        Download all images from a Google Drive folder to local storage.
        
        Args:
            folder_id: Google Drive folder ID
            destination_folder: Local folder to save images
            max_images: Maximum number of images to download (None for all)
            
        Returns:
            List of local file paths for downloaded images
        """
        # Get list of image files
        image_files = self.list_images_in_folder(folder_id)
        
        if not image_files:
            print("❌ No image files found in the specified folder")
            return []
        
        # Limit number of images if specified
        if max_images:
            image_files = image_files[:max_images]
        
        downloaded_paths = []
        
        print(f"⬇️ Downloading {len(image_files)} images...")
        
        for i, file_info in enumerate(tqdm(image_files, desc="Downloading")):
            # Generate consistent naming: frame_0001.jpg, frame_0002.jpg, etc.
            file_ext = Path(file_info['name']).suffix.lower()
            if not file_ext:
                file_ext = '.jpg'  # Default extension
            
            frame_name = f"frame_{i+1:04d}{file_ext}"
            destination_path = os.path.join(destination_folder, frame_name)
            
            if self.download_file(file_info['id'], destination_path):
                downloaded_paths.append(destination_path)
            else:
                print(f"⚠️ Failed to download {file_info['name']}")
        
        print(f"✅ Successfully downloaded {len(downloaded_paths)} images to {destination_folder}")
        return downloaded_paths
    
    def load_image_from_drive(self, file_id: str) -> Optional[np.ndarray]:
        """
        Load an image directly from Google Drive into memory as OpenCV format.
        
        Args:
            file_id: Google Drive file ID
            
        Returns:
            Image as numpy array (BGR format) or None if failed
        """
        if not self.service:
            raise RuntimeError("DriveLoader not authenticated")
        
        try:
            request = self.service.files().get_media(fileId=file_id)
            
            # Download to memory
            file_io = io.BytesIO()
            downloader = MediaIoBaseDownload(file_io, request)
            done = False
            while done is False:
                status, done = downloader.next_chunk()
            
            # Convert to OpenCV format
            file_io.seek(0)
            pil_image = Image.open(file_io)
            
            # Convert PIL to OpenCV (RGB to BGR)
            opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            return opencv_image
            
        except Exception as e:
            print(f"❌ Error loading image from Drive: {e}")
            return None
    
    def process_images_from_folder(self, 
                                  folder_id: str,
                                  max_images: Optional[int] = None) -> List[Tuple[str, np.ndarray]]:
        """
        Load all images from a Drive folder directly into memory.
        
        Args:
            folder_id: Google Drive folder ID
            max_images: Maximum number of images to process (None for all)
            
        Returns:
            List of tuples (filename, image_array)
        """
        # Get list of image files
        image_files = self.list_images_in_folder(folder_id)
        
        if not image_files:
            print("❌ No image files found in the specified folder")
            return []
        
        # Limit number of images if specified
        if max_images:
            image_files = image_files[:max_images]
        
        processed_images = []
        
        print(f"🖼️ Processing {len(image_files)} images from Drive...")
        
        for i, file_info in enumerate(tqdm(image_files, desc="Processing")):
            image = self.load_image_from_drive(file_info['id'])
            if image is not None:
                # Generate consistent frame name
                frame_name = f"frame_{i+1:04d}"
                processed_images.append((frame_name, image))
            else:
                print(f"⚠️ Failed to process {file_info['name']}")
        
        print(f"✅ Successfully processed {len(processed_images)} images")
        return processed_images


def setup_drive_credentials():
    """
    Helper function to guide users through setting up Google Drive credentials.
    """
    print("🔧 Setting up Google Drive API credentials:")
    print("\n1. For OAuth2 (recommended for personal use):")
    print("   - Go to https://console.cloud.google.com/")
    print("   - Create a new project or select existing one")
    print("   - Enable Google Drive API")
    print("   - Create credentials (OAuth 2.0 Client ID)")
    print("   - Download the credentials.json file")
    print("   - Place it in your project directory")
    
    print("\n2. For Service Account (for production/server use):")
    print("   - Go to https://console.cloud.google.com/")
    print("   - Create a service account")
    print("   - Download the service account key (JSON)")
    print("   - Share your Google Drive folder with the service account email")
    
    print("\n3. Get your Google Drive folder ID:")
    print("   - Open Google Drive in browser")
    print("   - Navigate to your folder with football frames")
    print("   - Copy the folder ID from the URL (after /folders/)")


if __name__ == "__main__":
    # Example usage
    setup_drive_credentials()
    
    # Example of how to use the DriveLoader
    print("\n" + "="*50)
    print("Example usage:")
    print("="*50)
    
    example_code = '''
# Initialize DriveLoader with OAuth2
loader = DriveLoader(
    credentials_path="credentials.json",
    use_service_account=False
)

# Download images from Drive folder
folder_id = "your_drive_folder_id_here"
downloaded_files = loader.download_images_from_folder(
    folder_id=folder_id,
    destination_folder="frames",
    max_images=10  # Limit for testing
)

# Or process images directly in memory (more efficient)
processed_images = loader.process_images_from_folder(
    folder_id=folder_id,
    max_images=10
)
'''
    
    print(example_code)