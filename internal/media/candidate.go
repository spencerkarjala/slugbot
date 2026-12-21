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
	// A Discord GIFV animation whose source is a video but whose reply is an animated image.
	videoBackedGIF bool
}

type Request struct {
	Kinds  []Kind
	Count  int
	Accept func(Candidate) bool
}
