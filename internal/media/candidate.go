package media

type Source int

const (
	SourceAttachment Source = iota
	SourceEmbed
	SourceComponent
	SourceLink
)

type Candidate struct {
	Kind      Kind
	URL       string
	MIME      string
	Filename  string
	Source    Source
	YouTubeID string
	// Nonzero for alternative representations of the same embed in a message.
	embedGroup int
	// A Discord GIFV animation whose source is a video but whose reply is an animated image.
	videoBackedGIF bool
}

type Request struct {
	Kinds  []Kind
	Count  int
	Accept func(Candidate) bool
}
