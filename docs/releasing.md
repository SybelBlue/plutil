# Releasing plutil

`vMAJOR.MINOR.PATCH` tags the source repository at a package release.
`course-vMAJOR.MINOR.PATCH` tags the corresponding course snapshot, with the
contents of `src/plutil` at its root for installation under `serverFilesCourse`.

Use a patch release for compatible fixes and a minor release for new APIs or
deprecations. While plutil is at `0.x`, put any intentional breaking change
in a minor release and call it out in the migration notes. Starting at `1.0`,
reserve breaking changes for a major release.

1. Update `[project].version` in `pyproject.toml` and refresh `uv.lock`. Include
   API changes and migrations in the release notes, for example {doc}`migration-0.3`.
2. Merge the release change and let the **Update release** workflow build the
   course snapshot. Fetch `main`, `release`, and their tags. Set `source_commit`
   to the merged commit with the intended version and `course_commit` to the
   generated snapshot commit. Use the snapshot SHA from the workflow run if
   `origin/release` has advanced.
3. Verify the snapshot files before creating either tag. The following commands
   use Bash and should both exit successfully.

   ```bash
   diff -u \
     <(git ls-tree "${source_commit}:src/plutil") \
     <(git ls-tree "$course_commit" | awk -F '\t' '$2 != ".gitignore" && $2 != "README.md"') &&
   git diff --exit-code "$source_commit" "$course_commit" -- .gitignore README.md
   ```

4. Set `version` to the version in the tagged source and create the matching
   annotated tags. The course tag records the source SHA for traceability.

   ```bash
   git tag -a "v$version" "$source_commit" -m "plutil $version"
   git tag -a "course-v$version" "$course_commit" \
     -m "plutil $version course snapshot from $source_commit"
   git push origin "refs/tags/v$version" "refs/tags/course-v$version"
   ```
