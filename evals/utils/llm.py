import os
import time
from typing import Set, Any, Callable
from openai import OpenAI, RateLimitError
from dotenv import load_dotenv

load_dotenv()

_client = None

def get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return _client

def retry_with_exponential_backoff(func: Callable, max_retries: int = 5, base_delay: float = 1) -> Any:
    """
    Execute a function with exponential backoff retry on rate limit errors.
    """
    for attempt in range(max_retries):
        try:
            return func()
        except RateLimitError as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            time.sleep(delay)
    raise Exception("Max retries exceeded")

def extract_entities_with_llm(
    text: str,
    system_message: str,
    user_prompt_template: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0,
    max_tokens: int = 500
) -> Set[str]:
    """
    Extract entities from text using LLM with exponential backoff retry.
    
    Args:
        text: The clinical text to analyze
        system_message: System message for the LLM
        user_prompt_template: User prompt template with {text} placeholder
        model: OpenAI model to use
        temperature: Temperature for generation
        max_tokens: Maximum tokens to generate
    
    Returns:
        Set of extracted entities (lowercased and stripped)
    """
    client = get_openai_client()
    
    def make_request():
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt_template.format(text=text)}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    response = retry_with_exponential_backoff(make_request)
    content = response.choices[0].message.content
    
    if not content:
        return set()
    
    content = content.strip()
    if not content:
        return set()
    
    entities = set()
    for line in content.split('\n'):
        line = line.strip()
        if line and not line.startswith('#'):
            line = line.lstrip('- ').lstrip('• ').lstrip('* ')
            if line:
                entities.add(line.lower().strip())
    
    return entities

