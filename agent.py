from dotenv import load_dotenv
from generate_reply import instruct
from livekit import agents, rtc
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    google,
    cartesia,
    deepgram,
    noise_cancellation,
    silero,
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel

load_dotenv()

# The same room name used in your frontend token server
ROOM_NAME = "sudGPT-voice-chat-room"


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=instruct)


async def entrypoint(ctx: agents.JobContext):
    # Only run if this is the correct room
    if ctx.room.name != ROOM_NAME:
        print(f"Agent dispatched to an invalid room: {ctx.room.name}. Ignoring.")
        await ctx.disconnect()
        return

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="multi"),
        llm=google.LLM(
            model="gemini-2.0-flash",
        ),
        tts=cartesia.TTS(
            model="sonic-2",
            voice="f786b574-daa5-4673-aa0c-cbe3e8534c02"
        ),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    # --- Listen for messages from frontend ---
    @ctx.room.on("data_received")
    async def on_data_received(ev: rtc.DataReceived):
        msg = ev.data.decode("utf-8")
        print(f"📩 Message from frontend: {msg}")

        # Simple echo back
        reply_text = f"🤖 Hello! You said: {msg}"
        print(f"Replying with: {reply_text}")

        # Send reply back to frontend
        await ctx.room.local_participant.publish_data(
            reply_text.encode("utf-8"),
            kind=rtc.DataPacketKind.RELIABLE,
        )

    # --- Start session ---
    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Optional: initial greeting from LLM
    await session.generate_reply(instructions=instruct)


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
