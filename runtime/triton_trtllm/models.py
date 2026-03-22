import asyncio
import logging
from typing import Optional
from fastapi import WebSocket

logger = logging.getLogger(__name__)


class SessionParams:
    """Параметры сессии WebSocket, парсятся из URL один раз при подключении"""
    
    def __init__(self, websocket: WebSocket, voice_id: str):
        self.voice_id = voice_id
        
        # Парсим параметры из URL query string
        query_params = dict(websocket.query_params)
        
        # Инициализируем и валидируем параметры генерации
        self.speed = self._parse_and_validate("speed", query_params.get("speed"))
        self.temperature = self._parse_and_validate("temperature", query_params.get("temperature"))
        self.top_p = self._parse_and_validate("top_p", query_params.get("topP"))
        self.top_k = self._parse_and_validate("top_k", query_params.get("topK"))
        self.repetition_penalty = self._parse_and_validate("repetition_penalty", query_params.get("repetitionPenalty"))
        
        url_params = []
        if self.speed is not None:
            url_params.append(f"speed={self.speed}")
        if self.temperature is not None:
            url_params.append(f"temp={self.temperature}")
        if self.top_p is not None:
            url_params.append(f"top_p={self.top_p}")
        if self.top_k is not None:
            url_params.append(f"top_k={self.top_k}")
        if self.repetition_penalty is not None:
            url_params.append(f"rep_penalty={self.repetition_penalty}")
        
        if url_params:
            logger.info(f"[{voice_id}] Session params from URL: {', '.join(url_params)}")
    
    def _parse_and_validate(self, param_name: str, value: Optional[str]) -> Optional[float]:
        """Парсит и валидирует параметр из URL"""
        if value is None:
            return None
        return self._validate_param(param_name, value)
    
    def get_param(self, message: dict, param_name: str, fallback_names: list = None, default=None):
        """
        Получить параметр из сообщения или использовать значение из URL
        
        Args:
            message: JSON-сообщение от клиента
            param_name: основное имя параметра в атрибуте класса
            fallback_names: список альтернативных имен параметра в сообщении
            default: значение по умолчанию если параметр не найден нигде
        """
        if fallback_names is None:
            fallback_names = []
        
        for name in fallback_names:
            value = message.get(name)
            if value is not None:
                return self._validate_param(param_name, value)
        
        # Берем из сессии
        session_value = getattr(self, param_name, None)
        if session_value is not None:
            return session_value
        
        # Возвращаем default
        return default
    
    def _validate_param(self, param_name: str, value):
        """Валидация и нормализация параметров"""
        if value is None:
            return None
        
        try:
            if param_name == "temperature":
                return max(0.01, min(2.0, float(value)))
            elif param_name == "top_p":
                return max(0.01, min(1.0, float(value)))
            elif param_name == "top_k":
                return max(1, min(100, int(value)))
            elif param_name == "speed":
                return max(0.5, min(3.0, float(value)))
            elif param_name == "repetition_penalty":
                return max(0.5, min(2.0, float(value)))
            else:
                return value
        except (ValueError, TypeError):
            return None
    
    def get_generation_params(self, message: dict):
        """
        Получить все параметры генерации сразу
        
        Returns:
            dict с параметрами: temperature, top_p, top_k, speed, repetition_penalty
        """
        return {
            'temperature': self.get_param(message, "temperature", ["Temperature", "temperature"], default=0.8),
            'top_p': self.get_param(message, "top_p", ["topP", "top_p"], default=0.95),
            'top_k': self.get_param(message, "top_k", ["topK", "top_k"], default=50),
            'speed': self.get_param(message, "speed", ["speed", "speed_ratio"], default=1.0),
            'repetition_penalty': self.get_param(message, "repetition_penalty", ["repetitionPenalty", "repetition_penalty"], default=1.1)
        }


class UserData:
    """Данные пользователя для async callback"""
    
    def __init__(self, loop):
        self._results = asyncio.Queue()
        self._loop = loop


class SessionStats:
    """Статистика сессии для логирования"""
    
    def __init__(self, voice_id: str):
        self.voice_id = voice_id
        self.start_time = asyncio.get_event_loop().time()
        self.requests_count = 0
        self.audio_chunks_sent = 0
        self.total_text_length = 0
        self.errors_count = 0
    
    def log_summary(self):
        """Вывести сводку по сессии"""
        duration = asyncio.get_event_loop().time() - self.start_time
        logger.info(
            f"Session Summary [{self.voice_id}]: "
            f"duration={duration:.2f}s, requests={self.requests_count}, "
            f"audio_chunks={self.audio_chunks_sent}, text_chars={self.total_text_length}, "
            f"errors={self.errors_count}"
        )