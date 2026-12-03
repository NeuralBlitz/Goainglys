package apps

import "testing"

func TestSearchPartialUnicode(t *testing.T) {
	r := NewAppRegistry()
	if err := r.RegisterApp(&App{ID: "unicode", Name: "Énergie Durable"}); err != nil {
		t.Fatal(err)
	}
	results := r.SearchApps("ÉNERGIE")
	if len(results) != 1 || results[0].ID != "unicode" {
		t.Fatal(results)
	}
}

func TestSearchOrderDeterministic(t *testing.T) {
	r := NewAppRegistry()
	results := r.SearchApps("")
	for i := 1; i < len(results); i++ {
		if results[i-1].ID >= results[i].ID {
			t.Fatal("unordered search")
		}
	}
}
