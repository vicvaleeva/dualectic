"""python -m dualectic.train TRAIN.xyz --out DIR [options], or evaluate MODEL.pt FILE.xyz."""

import sys

if len(sys.argv) > 1 and sys.argv[1] == "evaluate":
    from dualectic.train.errors import main

    main(sys.argv[2:])
else:
    from dualectic.train.cli import main

    main()
