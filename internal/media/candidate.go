package media

type Source int

const (
	SourceAttachment Source = iota
	SourceEmbed
	SourceComponent
)

type Candidate struct {
	Kind     Kind
	URL      string
	MIME     string
	Filename string
	Source   Source
}

type Request struct {
	Kinds []Kind
	Count int
}
