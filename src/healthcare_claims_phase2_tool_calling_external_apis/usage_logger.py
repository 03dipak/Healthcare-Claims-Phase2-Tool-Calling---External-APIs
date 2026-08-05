from typing import List, Dict

class UsageLogger:
    def __init__(self) -> None:
        self.final_response = ""

    def stream_callback(self, text: str) -> None:
        self.final_response += text

    def log(self, history: List[Dict[str, str]]) -> None:
        # Replace with real token/cost calculations later
        print("Logging usage for conversation:", len(history))