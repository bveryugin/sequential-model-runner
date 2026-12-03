How to use multiple LLM models locally sequentially with limited GPU resources (At one time only one model is available on GPU) ?

Give me a production ready python code with llama-cpp library.

Requirements:

1. Class name - SequentianModelRunner.
2. Explicit methods for:
   - load GGUF model (load_model)
   - unload model (unload_model)
3. Support models with multiple files (for example, VLM models, that use  main model file and mmproj file) 
 

Main Use Case:
1. Load model 1
2. Use model 1 one or multiple times
3. Unload model 1
4. Load model 2
5. Use model 2 one or multiple times
6. Unload model 2