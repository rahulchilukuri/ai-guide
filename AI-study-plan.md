# 3-month plan: agents track (about 1 hour a day)

This is a personal study plan that goes with the guide in [ai.md](ai.md) (see its section 11, "Skills and learning path"). It is not part of the guide itself.

**Starting point:** can read Python, no hands-on practice. **Budget:** about 13 weeks x 7 hours = roughly 90 hours. Weeks 12 and 13 are flexible, so if you fall behind, use them to catch up.

**Daily routine (60 minutes):** 10 min review yesterday's code and notes, 40 min build, 10 min write down what broke and what you learned (the failure journal below).

## Ground rules
- Type the code yourself. Do not paste in whole programs; you are training your hands.
- When you hit an error, read it first, then ask Claude to explain it instead of just fixing it.
- Ask Claude to explain any line you do not understand, and re-explain it back in your own words.
- Set a small monthly spend limit on your API account.

The dates in the chart are an example start (Monday 4 January 2027). Shift them to your own start date.

```mermaid
gantt
  title 3-month agents track
  dateFormat YYYY-MM-DD
  axisFormat Wk %W
  tickInterval 1week
  section Basics
  Python hands-on        :a1, 2027-01-04, 14d
  First model calls      :a2, after a1, 7d
  section Agents
  Tools                  :a3, after a2, 14d
  The agent loop         :a4, after a3, 14d
  Knowledge and memory   :a5, after a4, 14d
  section Production
  Reliability and evals  :crit, a6, after a5, 14d
  MCP and frameworks     :a7, after a6, 7d
  Capstone and review    :a8, after a7, 7d
```

| Weeks | Focus | What you do | Project (done when) |
|---|---|---|---|
| 1 to 2 | Python hands-on | Install Python, make a virtual environment, run scripts. Practice variables, lists, dicts, loops, functions, reading and writing files, JSON, `try/except`, installing packages, calling a web API with `requests`. | A script that calls a public API, parses the JSON, and saves results to a file. You can explain every line. |
| 3 | First model calls | Get an API key. Send a message, set a system prompt, change temperature and max tokens, print token counts and cost, ask for JSON output. | A command-line chatbot that keeps history. You can explain why the whole conversation is re-sent each turn. |
| 4 to 5 | Tools | Define a tool (name, description, input schema). Let the model request it, run it in your code, send the result back. Handle bad input and tool errors. | A chatbot with 3 tools: calculator, file reader, simple web or weather lookup. You have read the raw request and result messages. |
| 6 to 7 | The agent loop | Write the loop by hand (about 50 lines): call model, run tool calls, append results, repeat. Add a step limit, a cost limit, and logging of every step. | A research agent (search, read, summarize with sources) or a file-organizer agent in a sandbox folder. You can read a log and say why it did what it did. |
| 8 to 9 | Knowledge and memory | RAG: chunk documents, create embeddings, store in a vector database, retrieve top matches into the prompt. Add file-based memory. Practice summarizing old turns and clearing bulky tool results. | An agent that answers questions over your own documents and cites its sources. You can tell a retrieval failure from a model failure. |
| 10 to 11 | Reliability | Write 20 to 50 test tasks with expected outcomes and run the agent against them. Change one thing at a time and re-run. Add least-privilege tools and approval for risky actions. Test a prompt injection (a web page with hidden instructions). | A score table showing your latest change improved results. The injection test is written up. |
| 12 | MCP and frameworks | Connect your agent to an existing MCP server. Try one framework or SDK, and note what it hides compared with your own loop. Read about multi-agent patterns (no need to build). | Your agent using one MCP tool. A short note on framework versus hand-built. |
| 13 | Capstone and review | Pick one real job (triage email, track expenses, summarize a news feed) and give it tools, memory, evals, and logging. Review the whole file and update your notes. | A working agent you actually use, with a written README. |

## Progress tracker
- [ ] Weeks 1 to 2: Python script calling an API
- [ ] Week 3: CLI chatbot with history
- [ ] Weeks 4 to 5: chatbot with 3 tools
- [ ] Weeks 6 to 7: hand-built agent loop with logs and limits
- [ ] Weeks 8 to 9: RAG agent with citations
- [ ] Weeks 10 to 11: evals and injection test
- [ ] Week 12: MCP tool connected
- [ ] Week 13: capstone agent shipped

## Failure journal

Add a line each time something breaks.

| Date | What broke | Why | What fixed it |
|---|---|---|---|
| | | | |

## Notes on the plan
- Weeks 1 to 2 are deliberately all Python. Most beginner problems later are Python problems, not AI problems.
- If you finish a stage early, do not rush ahead. Add one more tool or one more test case instead.
- Evals (weeks 10 to 11) are the skill that separates working agents from demos, so protect that time.
