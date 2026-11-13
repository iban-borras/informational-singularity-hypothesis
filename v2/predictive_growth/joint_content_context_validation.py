"""B6dx independent tree-based checker; no producer imports or source I/O."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(word):
    """Parse balanced, nonempty finite groups, retaining occurrence identity."""
    groups, roots, stack = [], [], []
    for position, char in enumerate(word):
        if char == "(":
            node = dict(start=position, stop=None, parent=stack[-1] if stack else None,
                        items=[], children=[], rank=None)
            identity = len(groups)
            groups.append(node)
            if stack:
                groups[stack[-1]]["items"].append(identity)
                groups[stack[-1]]["children"].append(identity)
            else:
                roots.append(identity)
            stack.append(identity)
        elif char == ")":
            require(bool(stack), "Unmatched closing parenthesis")
            identity = stack.pop()
            node = groups[identity]
            require(bool(node["items"]), "Empty groups excluded")
            node["stop"] = position + 1
            node["rank"] = 1 + max((groups[j]["rank"] for j in node["children"]), default=0)
        else:
            require(char in "01", "Non-binary character")
            if stack:
                groups[stack[-1]]["items"].append(char)
            else:
                roots.append(char)
    require(not stack, "Unmatched opening parenthesis")
    return groups, roots


def prune(word):
    """One simultaneous pass, branching on the original tree's children."""
    groups, roots = parse(word)
    reduced = [None] * len(groups)
    for identity in range(len(groups)-1, -1, -1):
        node = groups[identity]
        if not node["children"]:
            reduced[identity] = "1" if all(x == "1" for x in node["items"]) else "0"
        else:
            reduced[identity] = "(" + "".join(reduced[x] if type(x) is int else x for x in node["items"]) + ")"
    return "".join(reduced[x] if type(x) is int else x for x in roots)


def marked(word, start):
    groups, _ = parse(word)
    found = [j for j, node in enumerate(groups) if node["start"] == start]
    require(len(found) == 1, "Marked occurrence start is not a group")
    identity = found[0]
    node = groups[identity]
    path = []
    current = identity
    while groups[current]["parent"] is not None:
        parent = groups[current]["parent"]
        rivals = [groups[j]["rank"] for j in groups[parent]["children"] if j != current]
        rival = max(rivals, default=0)
        rank = groups[current]["rank"]
        unique = rank > rival
        path.append([rank, groups[parent]["rank"], rival, unique])
        if not unique:
            break
        current = parent
    parent = node["parent"]
    return dict(content=word[node["start"]:node["stop"]], rank=node["rank"], path=path,
                parent_word=word[groups[parent]["start"]:groups[parent]["stop"]] if parent is not None else None)


def validate(vocabulary, result):
    contents, paths = vocabulary["contents"], vocabulary["old_paths"]
    require(len(contents) == len(set(contents)) == 8 and len(paths) == 5, "Fixed vocabulary")
    require(result["schema"] == "hsi-joint-content-context-v1", "Schema")
    require(result["historical_counts_read"] == result["historical_sources_parsed"] == 0,
            "Synthetic-only declaration")
    require(result["prior_B6dv_verdict"] == "does-not-pass-prespecified-criterion", "Prior negative retained")
    interiors = []
    for word in contents:
        groups, roots = parse(word)
        require(roots == [0] and groups[0]["rank"] == 2 and len(groups[0]["children"]) == 1,
                "Rank2 single-child literal")
        child = groups[groups[0]["children"][0]]
        require(child["rank"] == 1, "Original leaf")
        interiors.append(word[child["start"]:child["stop"]])
    require(len(result["links"]) == 8, "Complete eight links")
    for i, link in enumerate(result["links"]):
        reduced = prune(contents[i])
        matches = [j for j, leaf in enumerate(interiors) if reduced == leaf]
        require(link == dict(content_index=i, reduced_word=reduced, matching_inner_indices=matches),
                "Independently reconstructed link")
        require(matches == ([i+1] if i < 7 else []), "Only adjacent content matches")
        require(reduced != interiors[i], "Same-content obstruction")
    require(len(result["fixtures"]) == 35, "Complete35 source fixtures")
    seen = set()
    for row in result["fixtures"]:
        i, g = row["content_index"], row["path_index"]
        require(type(i) is int and type(g) is int and 0 <= i < 7 and 0 <= g < 5,
                "Declared fixture coordinates")
        require((i,g) not in seen and row["source_content_index"] == i+1, "Unique source fixture")
        seen.add((i,g))
        source = marked(row["source_word"], row["source_start"])
        require(source["content"] == contents[i+1] and source["path"] == paths[g], "Source content/path")
        target_path = [[2,3,1,True]] + [[step[0]+1, step[1]+1, step[2]+1, step[3]] for step in paths[g]]
        require(all(step[2] > 0 for step in paths[g]), "Positive old rivals")
        cases = row["cases"]
        kinds = [case["kind"] for case in cases]
        require(kinds == ["lift1", "lift2", "exterior_mutation", "no_exterior_lift"], "Complete ordered controls")
        for case in cases:
            info = marked(case["word"], case["marked_start"])
            require(info["content"] == contents[i] and info["rank"] == 2, "Marked content retained")
            if case["kind"] == "no_exterior_lift":
                require(info["path"] == [[2,3,0,True]] + target_path[1:], "Missing exterior-rival control")
            else:
                require(info["path"] == target_path, "Exact transformed path")
            if case["kind"] == "exterior_mutation":
                require(prune(info["parent_word"]) != contents[i+1], "Descriptor insufficient for parent content")
                require(prune(case["word"]) != row["source_word"], "Mutation affects full reduction")
            else:
                require(prune(case["word"]) == row["source_word"], "Independent whole-tree reduction")
                require(prune(info["parent_word"]) == contents[i+1], "Independent parent reduction")
        require(cases[0]["word"] != cases[1]["word"], "Distinct section images")
        a,b = cases[0],cases[2]
        require(a["marked_start"] == b["marked_start"] and len(a["word"]) == len(b["word"]),
                "Single exterior mutation preserves marked coordinates")
        changes = [j for j,(x,y) in enumerate(zip(a["word"],b["word"])) if x != y]
        require(len(changes) == 1 and a["word"][changes[0]] == "0" and b["word"][changes[0]] == "1"
                and changes[0] < a["marked_start"], "Exactly one earlier exterior0-to1 change")
    require(seen == {(i,g) for i in range(7) for g in range(5)}, "Complete Cartesian domain")
    return dict(status="verified", adjacent_literal_links=7, same_content_obstructions=8,
                source_fixtures=35, exact_joint_images=70, distinct_preimage_pairs=35,
                exterior_content_counterexamples=35, no_exterior_rival_controls=35,
                historical_counts_read=0, prior_B6dv_verdict="does-not-pass-prespecified-criterion")
