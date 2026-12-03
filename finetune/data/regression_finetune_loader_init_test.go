package data

import (
	"testing"

	"finetune/config"
)

func TestNewLoaderIteratesDistinctSamples(t *testing.T) {
	ds := &Dataset{Tokens: [][]int{{1}, {2}}, Labels: [][]int{{2}, {3}}}
	loader := NewDataLoader(ds, config.DataConfig{MaxLength: 1})
	for _, want := range []int{1, 2} {
		tokens, _, ok := loader.Next()
		if !ok || tokens[0] != want {
			t.Fatal(tokens, ok)
		}
	}
}

func TestCollatorEmptyAndNonzeroPadding(t *testing.T) {
	c := &Collator{maxLength: 3, padTokenID: 9}
	rows, _ := c.Collate([][]int{{1}})
	if rows[0][1] != 9 {
		t.Fatal(rows)
	}
	rows, mask := c.Collate(nil)
	if len(rows) != 0 || len(mask) != 0 {
		t.Fatal(rows, mask)
	}
}
