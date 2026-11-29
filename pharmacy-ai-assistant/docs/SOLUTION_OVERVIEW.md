# Omnichannel AI Assistant for a Community Pharmacy: Solution Overview

*Anonymised summary of a technical proposal. Client name and commercial terms are omitted.*

## Goal
One central "AI brain" (knowledge base + LLM) answering patients on the **phone, WhatsApp, Instagram, Facebook Messenger and the website**, instead of separate chatbots per platform. Top priority: a **voicebot** that handles high call volumes during *pharmacie de garde* (on-duty) hours in **French, English and Turkish**, and escalates anything medical to the pharmacists.

## Architecture
| Layer | Choice |
|---|---|
| Core LLM | Azure OpenAI (GPT-4o) or AWS Bedrock, provisioned in EU regions for data sovereignty |
| Voice orchestration | Vapi or Retell AI: sub-500 ms latency, natural interruptions, multilingual TTS |
| Telephony | French SIP trunk (e.g. OVHcloud) or Twilio, routing calls to the voice agent |
| Text channels | Twilio WhatsApp Business API + Meta Graph API (Instagram, Facebook) through a Node.js middleware |
| Knowledge base | Vector database with SOPs, opening hours, duty rota and service catalogue |

## Duty Mode voicebot
- Natural conversation, no "press 1" IVR menu.
- **Duty Mode toggle** in a secure web dashboard: one click switches every channel's greeting and system prompt to "we are the on-duty pharmacy and we are open". A working prototype of this panel is in [`../dashboard/index.html`](../dashboard/index.html).
- **Smart escalation:** location, parking, hours and basic availability are answered; any medical question triggers *"Let me transfer you to a pharmacist for your safety"* and a transfer to the counter.

## Security, privacy and French compliance
- **HDS** (Hébergeur de Données de Santé) certified hosting, physically within the EEA (HDS v2.0, 2024).
- **GDPR data minimisation:** PII purged at the end of each session; only anonymised transcripts kept for quality assurance.
- **Medical guardrails:** the assistant never diagnoses, prescribes or gives clinical advice; it is an operational assistant and triage tool.

## Roadmap
1. **Voicebot & Duty Mode MVP** (weeks 1–4): telephony, voice AI, multilingual voices, Duty Mode toggle, handover testing.
2. **Social omnichannel** (weeks 5–7): WhatsApp, Instagram, Messenger connected to the same brain; service knowledge.
3. **Web & booking** (weeks 8–9): website chat widget, appointment-tool integration (e.g. Doctolib).
4. **Later:** pharmacy POS/ERP integration (Pharmagest, SmartRx…) for live product recommendations; internal staff SOP assistant.
