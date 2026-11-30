package cria_test

import (
	"context"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/rivory/cria"
)

// Generate text: load, tokenize, decode the prompt, then sample one token at a time.
func Example() {
	model, err := cria.LoadModel("models/stories260K-f32.gguf", cria.DefaultModelParams())
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	ctx, err := cria.NewContext(model, cria.DefaultContextParams())
	if err != nil {
		log.Fatal(err)
	}
	defer ctx.Close()

	vocab, _ := model.Vocab()
	tokens, _ := vocab.Tokenize("Once upon a time", true, false)

	batch, _ := cria.NewBatch(ctx)
	defer batch.Close()
	for i, tok := range tokens {
		batch.Add(0, tok, cria.Pos(i), i == len(tokens)-1) // logits for the last token only
	}

	sampler, _ := cria.NewSamplerChain(cria.DefaultSamplerChainParams())
	defer sampler.Close()
	topK, _ := cria.NewTopKSampler(40)
	sampler.Add(topK) // the chain owns it now
	dist, _ := cria.NewDistSampler(cria.DefaultSeed)
	sampler.Add(dist)

	for i := 0; i < 32; i++ {
		if err := ctx.Decode(batch); err != nil {
			log.Fatal(err)
		}
		tok, err := sampler.Sample(ctx, -1)
		if err != nil || vocab.IsEOG(tok) {
			break
		}
		tokens = append(tokens, tok)

		batch.Clear()
		batch.Add(0, tok, cria.Pos(len(tokens)-1), true)
	}

	text, _ := vocab.Detokenize(tokens, true, false)
	fmt.Println(text)
}

// Format a conversation with a chat template. The result is a prompt: tokenize it with
// parseSpecial set, then decode and sample as in the example above.
func ExampleChatApplyTemplate() {
	prompt, err := cria.ChatApplyTemplate("chatml", []cria.ChatMessage{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Hello"},
	}, true)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(prompt)
	// Output:
	// <|im_start|>system
	// Be brief.<|im_end|>
	// <|im_start|>user
	// Hello<|im_end|>
	// <|im_start|>assistant
}

// Cancel a decode from a Go context: llama.cpp polls the callback after every compute-graph node,
// so a long prompt stops within milliseconds of the cancellation.
func ExampleContext_SetAbortCallback() {
	model, err := cria.LoadModel("models/stories260K-f32.gguf", cria.ModelParams{
		// cancel a slow model load the same way
		Progress: func(progress float32) bool { return true },
	})
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()
	ctx, err := cria.NewContext(model, cria.DefaultContextParams())
	if err != nil {
		log.Fatal(err)
	}
	defer ctx.Close()

	goCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := ctx.SetAbortCallback(func() bool { return goCtx.Err() != nil }); err != nil {
		log.Fatal(err)
	}

	batch, _ := cria.NewBatch(ctx)
	defer batch.Close()
	// ... add the prompt tokens to the batch, then:
	if err := ctx.Decode(batch); errors.Is(err, cria.ErrAborted) {
		fmt.Println("cancelled; the processed part of the batch is still in the KV cache")
	}
}

// Constrain generation to a grammar: here the answer can only be "yes" or "no". The same works
// for JSON or any GBNF grammar. Put the grammar before the sampler that picks the token.
func ExampleNewGrammarSampler() {
	model, err := cria.LoadModel("models/SmolLM2-135M-Instruct-Q4_K_M.gguf", cria.DefaultModelParams())
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()
	vocab, _ := model.Vocab()

	chain, _ := cria.NewSamplerChain(cria.DefaultSamplerChainParams())
	defer chain.Close()
	grammar, err := cria.NewGrammarSampler(vocab, `root ::= "yes" | "no"`, "root")
	if err != nil { // cria.ErrGrammar: it does not parse or has no root rule
		log.Fatal(err)
	}
	chain.Add(grammar)
	greedy, _ := cria.NewGreedySampler()
	chain.Add(greedy)

	// ... decode the prompt, then each step: token, err := chain.Sample(ctx, -1)
	// A token the grammar forbids can never be sampled, and Accept returns cria.ErrSamplerRejected
	// instead of crashing if you feed one by hand.
	fmt.Println("constrained")
}

// A prompt cache: decode a long prompt once, keep its KV state in a file, and start later
// generations from it. A restore brings back the KV cache but not the logits, so drop the last
// cached token and decode it again before sampling.
func ExampleContext_SaveSeqState() {
	model, err := cria.LoadModel("models/stories260K-f32.gguf", cria.DefaultModelParams())
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()
	ctx, _ := cria.NewContext(model, cria.DefaultContextParams())
	defer ctx.Close()
	mem, _ := ctx.Memory()

	var prompt []cria.Token // the tokens you decoded into sequence 0
	if err := ctx.SaveSeqState("prompt.cache", 0, prompt); err != nil {
		log.Fatal(err)
	}

	// later, in a fresh context:
	cached, err := ctx.LoadSeqState("prompt.cache", 0, 4096)
	if err != nil { // cria.ErrState: another model, too many tokens, a corrupt file...
		log.Fatal(err)
	}
	last := cached[len(cached)-1]
	end, _ := mem.SeqPosMax(0)
	mem.SeqRm(0, end, -1) // drop the last token and decode it again to get its logits
	batch, _ := cria.NewBatch(ctx)
	defer batch.Close()
	batch.AddTokens(0, []cria.Token{last}, end, true)
	ctx.Decode(batch)
	fmt.Println("resumed from the cache")
}

// Apply a LoRA adapter to one context without reloading the model, and switch it off again. The
// scale is 1 for the adapter as trained, 0 for off, and more to exaggerate it. The adapter must be
// made for the same base model (llama.cpp checks the architecture and tensor shapes).
func ExampleContext_SetAdapters() {
	model, err := cria.LoadModel("models/stories260K-f32.gguf", cria.DefaultModelParams())
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()
	adapter, err := model.LoadAdapter("my-adapter.gguf")
	if err != nil { // cria.ErrAdapterLoad: another base model, a malformed file...
		log.Fatal(err)
	}
	ctx, _ := cria.NewContext(model, cria.DefaultContextParams())
	defer ctx.Close()

	if err := ctx.SetAdapters([]*cria.Adapter{adapter}, []float32{1}); err != nil {
		log.Fatal(err)
	}
	// ... decode and sample with the fine-tuned behavior, then:
	ctx.SetAdapters(nil, nil) // back to the plain model
	adapter.Close()           // only allowed once no context has it set
	fmt.Println("adapter applied and removed")
}

// Load a model stored in several GGUF files, overriding a metadata value on the way. With the
// standard <name>-00001-of-00003.gguf naming, LoadModel(firstFile) finds the other parts by itself;
// LoadModelFromSplits takes any names, listed in order.
func ExampleLoadModelFromSplits() {
	params := cria.DefaultModelParams()
	params.KVOverrides = []cria.KVOverride{
		{Key: "llama.context_length", Value: 4096}, // an int, float, bool or string
	}
	model, err := cria.LoadModelFromSplits([]string{"weights-a.bin", "weights-b.bin", "weights-c.bin"}, params)
	if err != nil { // cria.ErrModelLoad: a missing, misordered or incomplete part...
		log.Fatal(err)
	}
	defer model.Close()
	fmt.Println(model.NCtxTrain())
}

// Shrink a model: quantize an f32 or f16 GGUF file to a smaller type. It runs on the CPU and can
// take a while for a big model, so cancel it through Abort (the partial output is removed).
func ExampleQuantize() {
	params := cria.DefaultQuantizeParams()
	params.FType = cria.FTypeMostlyQ4KM // or FTypeMostlyQ80, FTypeMostlyF16, ...
	params.Abort = func() bool { return false }

	if err := cria.Quantize("model-f16.gguf", "model-q4_k_m.gguf", params); err != nil {
		log.Fatal(err) // cria.ErrQuantize, cria.ErrAborted or cria.ErrInvalidArgument
	}
	fmt.Println("quantized")
}
