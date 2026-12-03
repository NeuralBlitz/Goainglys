package experience_store

import (
	"os"
	"path/filepath"
	"testing"

	"self_improving_agents/core"
)

func TestLoadEnforcesCapacity(t *testing.T) {
	path := filepath.Join(t.TempDir(), "experiences.json")
	if err := os.WriteFile(path, []byte("[{},{},{}]"), 0600); err != nil {
		t.Fatal(err)
	}
	s := NewStore(2)
	if err := s.Load(path); err != nil {
		t.Fatal(err)
	}
	if len(s.GetAll()) != 2 {
		t.Fatal(len(s.GetAll()))
	}
	s.Store(core.Experience{})
	if len(s.GetAll()) != 2 {
		t.Fatal(len(s.GetAll()))
	}
}
