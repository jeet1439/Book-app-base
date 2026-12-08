# How a shelf photo becomes a list of book titles

## 1. You choose a photo

When you open the app, Flask sends your browser the upload page. Choosing a photo shows a preview. Clicking **Read titles** sends the image to `POST /books` and keeps the page open while the server reads it. [Page route in app.py](app.py#L21) · [Upload form handlers in index.html](templates/index.html#L56)

## 2. Flask prepares the image

The `books()` function opens the file, checks its size, shrinks large photos and uses the camera’s orientation information to turn the image the right way up. If the file is unreadable, the browser gets an error message. On the first successful upload, Flask creates a `ShelfReader` and loads its models. Later uploads reuse that reader. [books() in app.py](app.py#L39)

## 3. The reader finds the words

A shelf can have upright covers beside spines with sideways lettering. `ShelfReader.read()` reads the photo twice, turning it a quarter turn for the second pass. For each line it can read, it keeps the words and their position in the original photo. That position matters because two words close together might belong to different books. [ShelfReader.read() in shelf.py](shelf.py#L99)

## 4. The reader works out which words belong together

A book detector draws an imaginary rectangle around each cover or spine it recognizes. The reader assigns each line of text to the rectangle that fits it best. If several lines fall outside those rectangles, it takes a closer look at that part of the photo. If it still finds too few book boundaries, it uses the direction and spacing of the lettering to group lines along likely spines. [read_regions() in covers.py](covers.py#L335) · [Spine fallback in shelf.py](shelf.py#L136)

## 5. The reader picks a title for each book

Imagine a cover with **The** on one line, **Hobbit** below it and **J. R. R. Tolkien** near the bottom. The reader uses letter size, spacing and reading order to join the first two lines into *The Hobbit*. It also checks the wording against a local list of titles and authors. A readable surname like *Tolkien* can help confirm a match when a title letter is blurry. If the fair supplied an inventory, the reader also considers those titles. When there is no clear match, it can return the words it read directly from the cover. [read_cover() in covers.py](covers.py#L274) · [TitleReference.resolve() in title_reference.py](title_reference.py#L62)

## 6. You see the results

The server collects the titles and lists each one once, even if the shelf contains several copies. Its response includes the text and image locations behind each result. The page takes the titles from that response and displays them as a numbered list. If the list is empty, it suggests trying a closer photo with the lettering in focus. [format_books() in shelf.py](shelf.py#L155) · [Results display in index.html](templates/index.html#L81)
