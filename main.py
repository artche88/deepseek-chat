from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict
import json
import asyncio
from datetime import datetime
import httpx
import os
from dotenv import load_dotenv
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI(title="DeepSeek Collaborative Chat")

# Настройки CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Модели данных
class Message(BaseModel):
    user: str
    text: str
    timestamp: str

class ChatRoom:
    def __init__(self):
        self.messages: List[Dict] = []
        self.active_connections: List[WebSocket] = []
        self.chat_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.json")
        self.load_chat_history()
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass
    
    def load_chat_history(self):
        """Загрузить историю чата из файла"""
        try:
            if os.path.exists(self.chat_file):
                with open(self.chat_file, 'r', encoding='utf-8') as f:
                    self.messages = json.load(f)
                logger.info(f"Загружено {len(self.messages)} сообщений из файла")
            else:
                self.messages = []
                logger.info("Файл истории не найден, создан новый чат")
        except Exception as e:
            logger.error(f"Ошибка при загрузке истории чата: {e}")
            self.messages = []
            # Создаем приветственное сообщение
            self.messages.append({
                "id": 1,
                "user": "DeepSeek AI",
                "text": "Добро пожаловать в совместный чат с DeepSeek AI! История сообщений сохраняется между перезапусками.",
                "timestamp": datetime.now().isoformat(),
                "type": "ai"
            })
    
    def save_chat_history(self):
        """Сохранить историю чата в файл"""
        try:
            # Ограничиваем размер истории (последние 1000 сообщений)
            if len(self.messages) > 1000:
                messages_to_save = self.messages[-1000:]
                logger.info(f"История чата ограничена до 1000 сообщений (было {len(self.messages)})")
            else:
                messages_to_save = self.messages
            
            with open(self.chat_file, 'w', encoding='utf-8') as f:
                json.dump(messages_to_save, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Сохранено {len(messages_to_save)} сообщений в файл")
        except Exception as e:
            logger.error(f"Ошибка при сохранении истории чата: {e}")
    
    def add_message(self, message: dict):
        """Добавить сообщение и сохранить в файл"""
        self.messages.append(message)
        self.save_chat_history()
    
    def get_recent_messages(self, limit: int = 50):
        """Получить последние сообщения"""
        return self.messages[-limit:]
    
    def search_messages(self, keyword: str, limit: int = 20):
        """Поиск сообщений по ключевому слову"""
        results = []
        for msg in reversed(self.messages):
            if keyword.lower() in msg.get('text', '').lower() or keyword.lower() in msg.get('user', '').lower():
                results.append(msg)
                if len(results) >= limit:
                    break
        return results

chat_room = ChatRoom()

# Конфигурация DeepSeek API
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-api-key-here")
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

async def get_deepseek_response(user_message: str, context: List[Dict] = None) -> str:
    """Получение ответа от DeepSeek API"""
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "your-api-key-here":
        return "⚠️ API ключ не настроен. Пожалуйста, настройте DEEPSEEK_API_KEY в .env файле"
    
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    
    messages = []
    if context:
        # Берем последние 10 сообщений как контекст, но только от AI и пользователей
        recent_context = []
        for msg in context[-10:]:
            role = "assistant" if msg.get("type") == "ai" else "user"
            recent_context.append({"role": role, "content": msg.get("text", "")})
        messages.extend(recent_context)
    
    messages.append({"role": "user", "content": user_message})
    
    payload = {
        "model": "deepseek-chat",
        "messages": messages,
        "stream": False,
        "max_tokens": 1000,
        "temperature": 0.7
    }
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(DEEPSEEK_API_URL, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP ошибка от DeepSeek API: {e.response.status_code} - {e.response.text}")
        return f"❌ Ошибка API: {e.response.status_code}"
    except Exception as e:
        logger.error(f"Ошибка при обращении к DeepSeek API: {e}")
        return f"❌ Ошибка соединения с DeepSeek. Попробуйте позже."

# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await chat_room.connect(websocket)
    try:
        # Отправляем историю чата новому пользователю
        if chat_room.messages:
            await websocket.send_json({
                "type": "history",
                "data": chat_room.get_recent_messages(100)  # Последние 100 сообщений
            })
        
        while True:
            data = await websocket.receive_json()
            
            if data["type"] == "message":
                user = data.get("user", "Аноним").strip()
                if not user:
                    user = "Аноним"
                text = data["text"].strip()
                
                if not text:
                    continue
                
                timestamp = datetime.now().isoformat()
                
                # Создаем сообщение пользователя
                message_data = {
                    "id": len(chat_room.messages) + 1,
                    "user": user,
                    "text": text,
                    "timestamp": timestamp,
                    "type": "user"
                }
                
                # Добавляем в историю
                chat_room.add_message(message_data)
                
                # Рассылаем всем
                await chat_room.broadcast({
                    "type": "new_message",
                    "data": message_data
                })
                
                # Если это вопрос к AI (заканчивается на ? или содержит вопросительные слова)
                is_question = (text.strip().endswith('?') or 
                             any(word in text.lower() for word in ['как', 'что', 'почему', 'зачем', 'когда', 'где']))
                
                if is_question:
                    # Отправляем уведомление о "печати"
                    await chat_room.broadcast({
                        "type": "ai_typing",
                        "user": "DeepSeek AI"
                    })
                    
                    # Получаем ответ от DeepSeek с контекстом последних 5 сообщений
                    context_messages = chat_room.get_recent_messages(5)
                    ai_response = await get_deepseek_response(text, context_messages)
                    
                    # Создаем сообщение от AI
                    ai_message_data = {
                        "id": len(chat_room.messages) + 1,
                        "user": "DeepSeek AI",
                        "text": ai_response,
                        "timestamp": datetime.now().isoformat(),
                        "type": "ai"
                    }
                    
                    # Добавляем в историю
                    chat_room.add_message(ai_message_data)
                    
                    # Рассылаем всем
                    await chat_room.broadcast({
                        "type": "new_message",
                        "data": ai_message_data
                    })
            
            elif data["type"] == "search":
                # Поиск по истории чата
                keyword = data.get("keyword", "").strip()
                if keyword:
                    results = chat_room.search_messages(keyword, 20)
                    await websocket.send_json({
                        "type": "search_results",
                        "data": results,
                        "keyword": keyword
                    })
    
    except WebSocketDisconnect:
        chat_room.disconnect(websocket)
        logger.info(f"Пользователь отключился. Осталось соединений: {len(chat_room.active_connections)}")
    except Exception as e:
        logger.error(f"Ошибка в WebSocket соединении: {e}")
        chat_room.disconnect(websocket)

# API endpoints
@app.get("/")
async def get_home():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>DeepSeek Collaborative Chat</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
    </head>
    <body>
        <h1>DeepSeek Collaborative Chat</h1>
        <p>Перейдите к <a href="/chat">чату</a> для использования.</p>
        <p>Статистика: {} сообщений в истории</p>
    </body>
    </html>
    """.format(len(chat_room.messages)))

@app.get("/chat")
async def get_chat_page():
    with open("chat.html", "r", encoding="utf-8") as f:
        content = f.read()
        # Добавляем статистику в заголовок
        content = content.replace(
            "DeepSeek Совместный Чат",
            f"DeepSeek Совместный Чат ({len(chat_room.messages)} сообщений в истории)"
        )
        return HTMLResponse(content)

@app.get("/api/stats")
async def get_stats():
    """Статистика чата"""
    total_messages = len(chat_room.messages)
    ai_messages = sum(1 for msg in chat_room.messages if msg.get("type") == "ai")
    user_messages = total_messages - ai_messages
    
    # Уникальные пользователи
    unique_users = set(msg.get("user", "") for msg in chat_room.messages)
    unique_users.discard("DeepSeek AI")
    
    return {
        "total_messages": total_messages,
        "ai_messages": ai_messages,
        "user_messages": user_messages,
        "unique_users": len(unique_users),
        "storage_size": os.path.getsize("chat_history.json") if os.path.exists("chat_history.json") else 0,
        "last_message": chat_room.messages[-1] if chat_room.messages else None
    }

@app.get("/api/messages")
async def get_messages(limit: int = 50, offset: int = 0):
    """Получить сообщения с пагинацией"""
    start = max(0, len(chat_room.messages) - offset - limit)
    end = len(chat_room.messages) - offset
    messages = chat_room.messages[max(0, start):end]
    
    return {
        "messages": messages,
        "total": len(chat_room.messages),
        "limit": limit,
        "offset": offset
    }

@app.get("/api/search")
async def search_messages(q: str = "", limit: int = 20):
    """Поиск по сообщениям"""
    if not q:
        return {"results": [], "count": 0}
    
    results = chat_room.search_messages(q, limit)
    return {
        "results": results,
        "count": len(results),
        "query": q
    }

@app.post("/api/backup")
async def create_backup():
    """Создать резервную копию чата"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = f"chat_backup_{timestamp}.json"
        
        with open(backup_file, 'w', encoding='utf-8') as f:
            json.dump(chat_room.messages, f, ensure_ascii=False, indent=2)
        
        return {
            "status": "success",
            "backup_file": backup_file,
            "message_count": len(chat_room.messages)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при создании бэкапа: {e}")

@app.post("/api/clear")
async def clear_chat_history(confirm: bool = False):
    """Очистить историю чата (требует подтверждения)"""
    if not confirm:
        raise HTTPException(status_code=400, detail="Требуется подтверждение (confirm=true)")
    
    # Сохраняем резервную копию перед очисткой
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = f"chat_clear_backup_{timestamp}.json"
    
    with open(backup_file, 'w', encoding='utf-8') as f:
        json.dump(chat_room.messages, f, ensure_ascii=False, indent=2)
    
    # Очищаем историю
    old_count = len(chat_room.messages)
    chat_room.messages = []
    
    # Добавляем системное сообщение
    chat_room.add_message({
        "id": 1,
        "user": "System",
        "text": f"История чата была очищена. Предыдущая история ({old_count} сообщений) сохранена в {backup_file}",
        "timestamp": datetime.now().isoformat(),
        "type": "system"
    })
    
    # Оповещаем всех подключенных пользователей
    await chat_room.broadcast({
        "type": "system_message",
        "data": {
            "text": f"История чата была очищена администратором. Начинаем с чистого листа!",
            "timestamp": datetime.now().isoformat()
        }
    })
    
    return {
        "status": "success",
        "message": f"История очищена. Создана резервная копия: {backup_file}",
        "old_count": old_count,
        "new_count": len(chat_room.messages)
    }

@app.post("/api/send")
async def send_message(message: Message):
    """Отправить сообщение через REST API"""
    message_data = {
        "id": len(chat_room.messages) + 1,
        "user": message.user,
        "text": message.text,
        "timestamp": message.timestamp or datetime.now().isoformat(),
        "type": "user"
    }
    
    chat_room.add_message(message_data)
    
    # Рассылаем через WebSocket
    await chat_room.broadcast({
        "type": "new_message",
        "data": message_data
    })
    
    return {"status": "success", "message": message_data}

# Middleware для сохранения при завершении
import atexit

def save_on_exit():
    """Сохранение истории при завершении приложения"""
    logger.info("Сохранение истории чата перед завершением...")
    chat_room.save_chat_history()
    logger.info("История чата сохранена")

atexit.register(save_on_exit)

# Авто-сохранение каждые 5 минут
async def auto_save():
    """Автоматическое сохранение каждые 5 минут"""
    while True:
        await asyncio.sleep(300)  # 5 минут
        chat_room.save_chat_history()
        logger.info("Авто-сохранение истории чата")

@app.on_event("startup")
async def startup_event():
    """Запуск авто-сохранения при старте"""
    asyncio.create_task(auto_save())
    logger.info(f"Чат запущен. Загружено {len(chat_room.messages)} сообщений")

@app.on_event("shutdown")
async def shutdown_event():
    """Сохранение при завершении"""
    save_on_exit()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)