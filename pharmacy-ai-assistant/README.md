# Pharmacy AI Assistant: Duty Mode Control Panel

Prototype front end for an omnichannel AI receptionist for a community pharmacy (phone voicebot, WhatsApp, Instagram, Facebook, web chat) with a one-click **Duty Mode** for *pharmacie de garde* nights.

![status](https://img.shields.io/badge/status-prototype-orange) ![languages](https://img.shields.io/badge/languages-FR%20%7C%20EN%20%7C%20TR-0a8f5a)

## What the panel does

- **Duty Mode switch:** flips the greeting and system prompt on every channel to "we are the on-duty pharmacy and we are open" (FR / EN / TR).
- **Channels:** enable or disable phone, WhatsApp, Instagram, Messenger and website chat.
- **Try the assistant:** a chat simulator with one-click sample questions in three languages. Routine questions (hours, duty status, address, parking, services, stock) are answered; anything matching an escalation keyword (dose, pregnant, allergy, chest pain, ordonnance, hamile…) is handed to a pharmacist.
- **Knowledge base & escalation keywords:** edit what the assistant may say and what must be escalated.
- **Anonymised conversation log:** stores only channel, language, topic and outcome, never message text.
- **Generated system prompt** and **Export config** (JSON) for the production voice and text agents.

The simulator uses simple rules so the panel works offline. In production the same prompt and keyword list drive the LLM (Azure OpenAI / Bedrock in EU regions) behind Vapi/Retell and Twilio/Meta.

## Run

Open `dashboard/index.html` in a browser. Settings are kept in the browser's local storage.

## Docs

- [`docs/SOLUTION_OVERVIEW.md`](docs/SOLUTION_OVERVIEW.md): architecture, compliance (HDS, GDPR) and roadmap (anonymised).
