/* Statically linked libraries expose thousands of C++ symbols per extension.
 * Keep C entry points such as PyInit_* and the MuJoCo API visible. */
{
  local: _Z*;
};
