"""Custom exceptions for the Jarvis architecture."""


class JarvisException(Exception):
    """Base exception for all Jarvis errors."""
    pass


class AgentException(JarvisException):
    """Exception raised by specialized agents."""
    def __init__(self, agent_name: str, message: str, original_exception: Exception = None):
        super().__init__(f"[{agent_name}] {message}")
        self.agent_name = agent_name
        self.original_exception = original_exception


class ResearchException(AgentException):
    """Exception raised during research operations."""
    def __init__(self, message: str, original_exception: Exception = None):
        super().__init__("ResearchAgent", message, original_exception)


class TavilySearchError(ResearchException):
    """Exception raised by Tavily search tool."""
    pass


class TavilyTimeoutError(TavilySearchError):
    """Exception raised when Tavily search operation times out."""
    pass


class LLMException(JarvisException):
    """Exception raised during LLM generation or parsing."""
    pass


class RouterException(JarvisException):
    """Exception raised during intent or complexity routing."""
    pass
