"""Test the AttnEngine backend with vLLM."""
import sys
sys.path.insert(0, '/workspace/attn-engine')

from attn_engine.vllm_backend import register, configure

configure(sink=32, window=256)
register()

from vllm import LLM, SamplingParams

def main():
    print("Loading model with CUSTOM (AttnEngine) backend...")
    try:
        llm = LLM(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            attention_backend="CUSTOM",
            gpu_memory_utilization=0.5,
            max_model_len=2048,
            enforce_eager=True,
        )
        print("Model loaded OK!")

        params = SamplingParams(temperature=0, max_tokens=50)
        prompts = [
            "The capital of France is",
            "In machine learning, attention mechanisms allow",
        ]

        outputs = llm.generate(prompts, params)
        for out in outputs:
            print(f"  Prompt: {out.prompt!r}")
            print(f"  Output: {out.outputs[0].text!r}")
            print()

        print("SUCCESS: vLLM + AttnEngine backend working!")

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
