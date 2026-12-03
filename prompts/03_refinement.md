Context:
Here is a main module of SequentianModelRunner - a process orchestrator for running LLMs sequentially managed my llama-server, ollama or vllm in the case of limited hardware.

Task:
Refine the class  SequentialModelRunner:
1) Make in a singleton (only on instance must exist; if the user try to create a class instance, the existeng instance has to be returned, in exists).
2) Implement a context manager to stop SequentialModelRunner automatically of context manager is used.

Source Code:
~~~



~~~
