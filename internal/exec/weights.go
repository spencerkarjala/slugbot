package exec

import (
	"encoding/json"
	"errors"
	"fmt"

	"slugbot/internal/cuda"
)

const weightPrefix = "__SLUGBOT_WEIGHTS__"

type weightSpec struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	Layout string `json:"layout"`
}

type weightBlock struct {
	spec  weightSpec
	block *cuda.Block
}
type weightStore map[string]weightBlock

type weightReply struct {
	Handle []byte `json:"handle"`
	Reuse  bool   `json:"reuse"`
}

// Only the first process populates a block. A failed exchange tears down
// the entire slot, so partial uploads can never be reused by another importer.
func (store *weightStore) reserve(payload []byte) (weightReply, error) {
	var spec weightSpec
	if err := json.Unmarshal(payload, &spec); err != nil {
		return weightReply{}, err
	}
	if spec.Name == "" || spec.Size <= 0 || spec.Layout == "" {
		return weightReply{}, errors.New("invalid model weight request")
	}
	if old, ok := (*store)[spec.Name]; ok {
		if old.spec != spec {
			return weightReply{}, fmt.Errorf("weight layout changed for %s", spec.Name)
		}
		return weightReply{old.block.Handle(), true}, nil
	}
	block, err := cuda.Allocate(spec.Size)
	if err != nil {
		return weightReply{}, fmt.Errorf("reserve %s: %w", spec.Name, err)
	}
	if *store == nil {
		*store = make(weightStore)
	}
	(*store)[spec.Name] = weightBlock{spec, block}
	return weightReply{block.Handle(), false}, nil
}

func (store weightStore) close() error {
	var err error
	for name, b := range store {
		err = errors.Join(err, b.block.Close())
		delete(store, name)
	}
	return err
}
