package tokenizer

import "testing"

func TestBasicVocabularyIsBijective(t *testing.T) {
	b := NewBasicTokenizer(2000)
	for token, id := range b.Vocab {
		if b.IdToToken(id) != token || id >= b.VocabSize() {
			t.Fatalf("%s: %d", token, id)
		}
	}
	b.AddTokens([]string{"new_token"})
	if b.TokenToId("new_token") >= b.VocabSize() {
		t.Fatal("noncontiguous token IDs")
	}
}

func TestSpecialTokensDoNotMutateInput(t *testing.T) {
	b := NewBasicTokenizer(20)
	source := []int{6, 99}
	b.BuildInputWithSpecialTokens(source[:1])
	if source[1] != 99 {
		t.Fatal(source)
	}
}

func TestSentencePairSegmentIDs(t *testing.T) {
	b := NewBasicTokenizer(20)
	_, _, ids := CreateSentencePair("the", "be", b)
	if len(ids) != 2 || ids[0] != 0 || ids[1] != 1 {
		t.Fatal(ids)
	}
}
