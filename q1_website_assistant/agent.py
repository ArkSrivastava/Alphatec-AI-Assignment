import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import requests

API_URL = "https://api.groq.com/openai/v1/chat/completions"
ENQUIRIES_FILE = Path("data/enquiries.csv")


def post_with_retry(url, **kwargs):
    """Retry short-lived rate limits, at most three times."""
    for attempt in range(4):
        response = requests.post(url, **kwargs)
        if response.status_code != 429 or attempt == 3:
            response.raise_for_status()
            return response
        try:
            delay = max(1, float(response.headers.get("retry-after", "10")) + 1)
        except ValueError:
            delay = 10
        if delay > 30:
            response.raise_for_status()
        print(f"Rate limit reached. Retrying in {delay:.1f} seconds...")
        time.sleep(delay)


def save_enquiry(name, email, requirement):
    """Append a confirmed enquiry to the local CSV file."""
    ENQUIRIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ENQUIRIES_FILE.exists() or ENQUIRIES_FILE.stat().st_size == 0

    # Avoid spreadsheet formulas in user-supplied cells.
    def safe_cell(value):
        return "'" + value if value.startswith(("=", "+", "-", "@")) else value

    with ENQUIRIES_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["timestamp", "name", "email", "requirement"])
        writer.writerow([
            datetime.now().astimezone().isoformat(timespec="seconds"),
            safe_cell(name), safe_cell(email), safe_cell(requirement)
        ])


TOOLS = [{
    "type": "function",
    "function": {
        "name": "save_enquiry",
        "description": "Save the locally validated enquiry after the customer confirms it.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False
        }
    }
}]


class EnquiryAgent:
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self.reset()

    def reset(self):
        self.stage = None
        self.details = {}

    def wants_enquiry(self, question):
        question = question.lower()
        return bool(re.search(
            r"\b(register|submit|save|create|raise|start|log|make)\b.{0,40}\b(enquiry|inquiry)\b"
            r"|\b(i want to|i would like to|i need to)\s+(get in touch|install|register an enquiry)\b",
            question
        )) or question.strip(" .!?") in ("enquiry", "inquiry")

    def handle(self, question):
        """Return an enquiry response, or None for ordinary RAG questions."""
        question = " ".join(question.split())
        command = question.lower().strip(".!? ")

        if self.stage is not None and command in ("cancel", "cancel enquiry", "stop"):
            self.reset()
            return "Enquiry cancelled. Nothing was saved."

        if self.stage is None:
            if not self.wants_enquiry(question):
                return None
            self.stage = "name"
            return ("I can register a demo enquiry locally. It will not be sent to Alphatec. "
                    "Type 'cancel' at any time. What is your name?")

        if self.stage == "name":
            if not 2 <= len(question) <= 80 or not any(c.isalpha() for c in question):
                return "Please enter a valid name."
            self.details["name"] = question
            self.stage = "email"
            return "What is your email address?"

        if self.stage == "email":
            if len(question) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", question):
                return "Please enter a valid email address."
            self.details["email"] = question
            self.stage = "requirement"
            return "Please describe your AV requirements."

        if self.stage == "requirement":
            if not 5 <= len(question) <= 1000:
                return "Please describe your requirements in 5 to 1000 characters."
            self.details["requirement"] = question
            self.stage = "confirm"
            return (f"Please confirm your enquiry:\n"
                    f"Name: {self.details['name']}\n"
                    f"Email: {self.details['email']}\n"
                    f"Requirement: {self.details['requirement']}\n"
                    "Type 'yes' to save locally or 'no' to cancel.")

        if self.stage == "confirm":
            if command == "no":
                self.reset()
                return "Enquiry cancelled. Nothing was saved."
            if command != "yes":
                return "Please type 'yes' to confirm or 'no' to cancel."
            return self.execute_tool()

    def execute_tool(self):
        """Let Groq choose a tool; execute only the allowed function."""
        response = post_with_retry(
            API_URL,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content":
                     "You are an enquiry agent. Call save_enquiry if the customer "
                     "has confirmed complete, validated enquiry details. Otherwise do not call it."},
                    {"role": "user", "content":
                     "All three enquiry fields have been collected and validated locally. "
                     "The customer explicitly confirmed: yes, save my enquiry locally."}
                ],
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.1,
                "reasoning_effort": "low",
                "max_completion_tokens": 512
            },
            timeout=45
        )
        message = response.json()["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if len(calls) != 1:
            return "Enquiry not saved. Type 'yes' to retry or 'cancel' to stop."
        function = calls[0].get("function", {})
        if function.get("name") != "save_enquiry" or json.loads(function.get("arguments", "null")) != {}:
            return "Invalid tool call. Nothing saved. Type 'yes' to retry or 'cancel' to stop."
        if self.stage != "confirm" or set(self.details) != {"name", "email", "requirement"}:
            return "Enquiry not saved: confirmation or details missing."
        save_enquiry(**self.details)
        self.reset()
        return "Your enquiry has been saved in the local system. Thank you!"
