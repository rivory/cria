package cria_test

import (
	"fmt"
	"log"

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
