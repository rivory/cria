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
