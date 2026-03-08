"""
Gemini API Wrapper Module
"""
import os
import json
from google import genai
from google.genai import types
from typing import List, Dict, Generator
from dotenv import load_dotenv
from .common import PoseRequest, system_instruction, temperature

class GeminiAgent:
    """
    Wrapper for Google Gemini API.
    """
    def __init__(self, api_key: str = None, model_name: str = "gemini-3-flash-preview"):
        """
        Initialize the Gemini Agent.
        
        Args:
            api_key: Google API Key. If None, tries to fetch from os.environ["GOOGLE_API_KEY"].
            model_name: Name of the Gemini model to use.
        """

        load_dotenv()
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google API Key must be provided or set in GOOGLE_API_KEY environment variable.")
        
        self.client = genai.Client(api_key=self.api_key)
        self.model_name = model_name
        self.system_instruction = system_instruction
        self.temperature = temperature

    def generate_response(self, history: List[Dict[str, str]]) -> PoseRequest:
        """
        Generates a response from Gemini based on the chat history.

        Args:
            history: List of message dictionaries, e.g., [{"role": "user", "content": "..."}]
        
        Returns:
            The generated response as a PoseRequest object.
        """
        chat_history = self._convert_history(history[:-1])
        config = types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            response_mime_type="application/json",
            response_schema=PoseRequest,
            temperature=self.temperature,
        )
        last_message = history[-1]["content"] if history else ""
        
        # New SDK Chat implementation
        agent = self.client.chats.create(
            model=self.model_name,
            config=config,
            history=chat_history
        )
        response = agent.send_message(last_message)

        try:
            result_dict = json.loads(response.text)
            res = PoseRequest(**result_dict)
        except json.JSONDecodeError:
            res = PoseRequest(
                reasoning="Error parsing JSON",
                converted="",
                reply="Oops! Something went wrong."
            )

        return res

    def stream_response(self, history: List[Dict[str, str]]) -> Generator[str, None, None]:
        """
        Streams a response from Gemini.
        """
        gemini_history = self._convert_history(history[:-1])
        last_message = history[-1]["content"] if history else ""
        
        agent = self.client.chats.create(
            model=self.model_name,
            history=gemini_history
        )
        
        response = agent.send_message(last_message, stream=True)
        
        for chunk in response:
            if chunk.text:
                yield chunk.text

    def _convert_history(self, history: List[Dict[str, str]]) -> List[types.Content]:
        """
        Converts internal message format to Gemini's history format.
        Internal: role="user"|"agent"
        Gemini: role="user"|"model"
        """
        contents = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])]
                )
            )
        return contents
