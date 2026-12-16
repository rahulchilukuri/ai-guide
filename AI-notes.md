# Notes for maintaining ai.md

This file is for whoever edits [ai.md](ai.md). It is not part of the guide itself. The guide is published at https://rahulchilukuri.github.io/ai-guide/ (repository: https://github.com/rahulchilukuri/ai-guide).

## Where new notes go

| If the note is about... | Put it in |
|---|---|
| What an LLM is, the overall picture | 1. Big picture |
| Neurons, layers, how networks learn | 2. Neural networks |
| Tokens, embeddings, weights, attention, context window | 3. Anatomy of an LLM |
| Pretraining, fine-tuning, RLHF | 4. How a model is trained |
| What the model does or does not remember | 5. Memory |
| Tools, loops, harnesses, MCP, RAG, agent patterns | 6. Agents |
| How to build a tool, a skill, or an MCP server, with examples | 6. Agents, in the "Building a tool", "Building a skill" and MCP subsections |
| Serving, latency, cost, gateways, LLMOps | 7. Running models in production |
| Coding agents, spec-driven development, Spec Kit | 8. Agentic software development |
| Failure modes, attacks, safeguards | 9. Safety and risks |
| A new term | 10. Glossary (right group, alphabetical) |
| Skills needed, career paths, study order, practice projects | 11. Skills and learning path |
| Optional or advanced detail | A "Going deeper" subsection of the relevant section |
| Personal study plans and progress | AI-study-plan.md |

## Update rules

- Keep each topic in one place and link to it from elsewhere instead of repeating it.
- Start each section with an "In short" line.
- Define every new term where it is first used in the text, not only in the glossary.
- Put optional or advanced material in a "Going deeper" subsection so a first read stays simple.
- Use real headings (`###`), not bold lines, so the sidebar contents and links work.
- Keep personal notes and study plans out of ai.md.
- Add a changelog entry below for every change.

## Diagrams

Written in Mermaid (code blocks tagged `mermaid`). GitHub renders them, and so does `index.html`. Use a diagram for flows, loops and "where does this live" questions; keep worked examples (actual numbers, actual messages) as plain text blocks. If a diagram has a syntax error, `index.html` shows its source with a note and the rest of the page still loads.

## Planned topics

- Hands-on code examples for the API, tools, and the agent loop (after the Python weeks in section 11)
- Multimodal models
- Writing good tool descriptions and system prompts
- Put sections 7 and 8 (production, agentic development) after Safety, or mark them Advanced in the contents (the Start here section already calls them more technical)
- A "Putting it together" walkthrough: one chat message traced from keypress to reply
- A single A to Z glossary index
- Split section 6 (about 300 lines) into two or three sections
- Turn the plain "(section N)" references into links
- Shorten the long table cells in section 11

## Changelog

- 2026-12-14: Created. Added LLM basics, agent architecture, glossary, risks, learning path.
- 2026-12-14 (rev 2): Added tokens, embeddings, parameters/weights, training, context length. Added glossary terms.
- 2026-12-14 (rev 3): Added neural networks and memory. Added glossary terms.
- 2026-12-14 (rev 4): Restructured into Parts A to C in learning order. Merged overlapping content so each topic lives in one place (training and weights now in sections 2 to 4; contradicting-information material moved to Safety). Added "How to read and update" guide, "In short" lines, cross-references, and a glossary grouped by section.
- 2026-12-14 (rev 5): Expanded context window in section 3 (contents, consequences). Added context management to section 6: strategy table, compaction, practical habits. Added glossary terms: compaction, truncation. Updated context window entry.
- 2026-12-14 (rev 6): Expanded section 9 into "Skills and learning path": skills tables for the models path and the agents path, overlap, suggested order, extended practice checklist. Added a row to the update guide.
- 2026-12-14 (rev 7): Added 3-month agents-track plan to section 9 (week-by-week table, daily routine, ground rules, progress tracker, failure journal), tailored to Python reading-level and 1 hour a day.
- 2026-12-14 (rev 8): Added "Tools versus skills" subsection to section 6 (two-halves model of tools, on-demand loading of skills, comparison tables, context vs harness sketch). Added glossary terms: tool definition, tool implementation, progressive loading; updated skill entry.
- 2026-12-14 (rev 9): Gap fixes after a top-to-bottom read. Section 1: where LLMs fit, worked next-token example, training vs inference, pipeline key. Section 2: neuron example, vectors and matrices, loss and gradient descent intuition, overfitting. Section 3: attention explained, positional information, sampling and temperature, token scale, input vs output limits, two meanings of embedding, quantization. Section 4: training data, base vs instruct models, RLHF steps, reasoning models, scaling, how to give a model new information. Section 5: links to attention and RAG. Section 6: single call vs workflow vs agent, worked tool-call example with message roles, ReAct and stop conditions, MCP, RAG steps, evals and observability, guardrails. Section 7: prompt injection example and mitigations, jailbreaks, privacy, bias, backdoor defined. Glossary: about 40 new terms; temperature moved to section 3 group. Labeled product-specific content.
- 2026-12-15 (rev 10): Added Mermaid diagrams: where LLMs fit, training vs inference, pipeline, neuron, learning loop, transformer stack, attention, context window, sampling, training pipeline, RLHF, new-information decision, memory, agent loop, call/workflow/agent decision, tool-call sequence, ReAct, tools vs skills, MCP, RAG, evals loop, guardrails, prompt injection, two paths, 3-month Gantt. Replaced the ASCII-art structure diagrams; kept worked examples as text. Fixed ai.html (broken CDN links) and added Mermaid rendering and heading anchors.
- 2026-12-15 (rev 11): Filled gaps. Section 1: kinds of learning, classical ML vs deep learning. Section 2: training vocabulary, classifier metrics, other architectures and transformer layouts. Section 3: residual connections, BPE, mixture of experts, KV cache, lost in the middle. Section 4: LoRA/PEFT, distillation, open vs closed models, benchmarks. Section 6: prompt and context engineering, production RAG, building patterns with orchestrator diagram, subagents, computer use, frameworks, A2A, durable execution. New section 7 (running models in production) and section 8 (agentic software development, including a brief on GitHub Spec Kit). Old sections 7 to 12 renumbered 9 to 14. Glossary: about 45 new terms in new Production and Agentic development groups and existing groups.
- 2026-12-15 (rev 12): Restructured for first-time readers. Added "Start here" (five-line summary, first words, how to read). Section 1 now leads with the next-token example; the AI/ML taxonomy moved to a "Going deeper" block at its end. Section 2's extra vocabulary, classifier metrics and architectures moved into a "Going deeper" block. Defined harness, system prompt, tools, RAG, GPU, API, JSON and schema where first used, and added seven "Big picture" glossary terms. Replaced bold pseudo-headings with real headings and added a jump list to section 6. Moved the update guide, planned topics and changelog to this file and the 3-month plan to AI-study-plan.md. Rewrote ai.html: a failing diagram no longer blanks the page, and added a sidebar contents and back-to-top link.
- 2026-12-15 (rev 13): Renamed AI.md to ai.md (lowercase, to match ai.html; GitHub Pages file names are case-sensitive). Updated ai.html and the links in the notes and study-plan files.
- 2026-12-15 (rev 14): Section 6: added "Building a tool" (definition, implementation, loop wiring, testing, design habits) and "Building a skill" (folder layout, SKILL.md, writing the description, three loading levels, testing, where to put it) worked examples. Expanded MCP with roles, the three server offerings (tools, resources, prompts), transports (stdio, Streamable HTTP), the messages on the wire, a small Python server, connecting it to a host, and security and context-cost guidance. Added "Choosing: tool, skill, MCP server, or instructions?" with a decision diagram. Glossary: 11 new terms. Practice checklist: write a skill, wrap a tool as an MCP server. Code examples were run; the MCP example targets version 2 of the official Python SDK (the class is named FastMCP in 1.x).
- 2026-12-15 (rev 15): Moved the guide out of rahulchilukuri/rahulchilukuri into its own public repository, rahulchilukuri/ai-guide, keeping only the AI commits. ai.html renamed to index.html so the page is served at the site root; links and the GitHub fallback URL updated; added README.md and .nojekyll.
- 2026-12-15 (rev 16): Section 7: added "KV cache in depth" (what is cached and why not queries, a decode-step diagram, size formula with a worked 70B example, GPU memory budget chart and concurrency math, GQA/MQA/MLA/quantization/sliding-window comparison, paged cache, prefix sharing, behavior when memory runs out, disaggregated serving, self-check questions). Linked from section 3. Glossary: 4 new production terms.
