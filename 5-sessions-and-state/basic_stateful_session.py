import uuid

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from question_answering_agent import question_answering_agent


load_dotenv()


# Create a new session service to store state
# InMemorySessionService stores sessions in memory, good for development.
# For production, consider DatabaseSessionService for persistence.
session_service_stateful = InMemorySessionService()

initial_state = {
    "user_name": "Yudhajit Chowdhury",
    "user_preferences": """
        I like to play Pickleball, Disc Golf, and Tennis.
        My favorite food is Mexican.
        My favorite TV show is Game of Thrones.
        Loves it when people like and subscribe to his YouTube channel.
    """,
}

# Define constants for the application
APP_NAME = "Yudhajit Bot"
USER_ID = "yudhajit_chowdhury"
SESSION_ID = str(uuid.uuid4())
# Create a NEW session with initial state
stateful_session = session_service_stateful.create_session(
    app_name=APP_NAME,
    user_id=USER_ID,
    session_id=SESSION_ID,
    state=initial_state,
)
logging.info("CREATED NEW SESSION:")
logging.info(f"\tSession ID: {SESSION_ID}")

# Initialize the Runner with the question answering agent and the session service
runner = Runner(
    agent=question_answering_agent,
    app_name=APP_NAME,
    # Use the stateful session service to persist state across agent calls
    # If you were to use a stateless session_service, the agent would not remember anything
    session_service=session_service_stateful,
)

new_message = types.Content(
    role="user", parts=[types.Part(text="What is Yudhajit's favorite TV show?")]
)

# Run the agent with the message and print the final response
for event in runner.run(
    user_id=USER_ID,
    session_id=SESSION_ID,
    new_message=new_message,
):
    # The agent returns a stream of events,
    # so we need to check if the event is the final response.
    if event.is_final_response():
        if event.content and event.content.parts:
            print(f"Final Response: {event.content.parts[0].text}")

print("==== Session Event Exploration ====")
session = session_service_stateful.get_session(
    app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
)

# Log final Session state
print("=== Final Session State ===")
for key, value in session.state.items():
    # Loop through all the keys in the session state
    print(f"{key}: {value}")
