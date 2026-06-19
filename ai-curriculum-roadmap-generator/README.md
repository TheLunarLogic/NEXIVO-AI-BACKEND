## Learning Coach Overview

Generate personalized learning curriculum and discover high-quality learning resources with AI. Learning Coach is an intelligent AI-powered system that analyzes user learning goals and creates optimized learning plans. Using advanced reasoning capabilities, it determines the appropriate learning duration (defaulting to 12 weeks if not specified) and generates personalized learning experiences through two specialized agents:

- **CurriculumAgent**: Analyzes learning goals and user-specified timeframes to create structured learning curricula.
- **ResourceAgent**: Discovers and recommends high-quality learning resources for each topic.

## Features

- **Smart Duration Analysis**: Intelligently determines required learning duration based on goals and complexity.
- **Flexible Timeframes**: Adheres to user-specified learning durations when provided.
- **Curated Resources**: High-quality learning materials for each topic.
- **Resource Diversity**: Mix of videos, articles, courses, and documentation.
- **Project-Based Learning**: Hands-on projects to reinforce concepts.
- **Progressive Learning**: Structured advancement from basics to advanced topics.
- **Enhanced Reasoning**: Utilizes think tool methodology for improved learning path analysis.

## Quick Start

1. Create and activate a virtual environment:

	```bash
	python3 -m venv .venv
	source .venv/bin/activate
	```

2. Install dependencies:

	```bash
	pip install -r requirements.txt
	```

3. Configure environment variables in `.env` (example):

	```env
	MODEL_API_KEY=your_api_key
	MODEL_ID=gemini-2.5-flash
	```

4. Run the Streamlit app:

	```bash
	python3 -m streamlit run streamlit_ui/frontend.py
	```
