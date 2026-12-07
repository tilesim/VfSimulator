foreach(test IN ITEMS input_api address_state predicate_register membar_timing components parameters programmatic cce execution_fast_paths compact_execution scoring_stream scoring_counters carried_lifetime loop_state_retirement)
  add_executable(vfsim_${test}_test ${test}_test.cpp)
  target_link_libraries(vfsim_${test}_test PRIVATE vfsim::native_core)
  add_test(NAME vfsim_${test}_test COMMAND vfsim_${test}_test)
endforeach()

# The streamed scoring route is opt-in through the CLI environment switch, so
# the unit test above cannot see the parsing. These run the real runner and
# assert the documented contract: only "1" enables it, --out_dir keeps the eager
# trace/export path, and --help documents the contract.
set(vfsim_cli $<TARGET_FILE:vfsim_native_json_runner>)
set(vfsim_loop_fixture ${CMAKE_CURRENT_SOURCE_DIR}/../../VFtest/canonical/fixtures/v1_valid_loop.json)
set(vfsim_carried_fixture ${CMAKE_CURRENT_SOURCE_DIR}/../../VFtest/canonical/fixtures/v1_valid_loop_carried.json)

function(vfsim_add_cli_stream_case name env_value expect_regex)
  set(workdir ${CMAKE_CURRENT_BINARY_DIR}/cli_${name})
  file(MAKE_DIRECTORY ${workdir})
  add_test(NAME vfsim_cli_stream_${name}
           COMMAND ${vfsim_cli} --trace ${ARGN})
  set_tests_properties(vfsim_cli_stream_${name} PROPERTIES
    WORKING_DIRECTORY ${workdir}
    ENVIRONMENT "VFSIM_SCORING_STREAM=${env_value}"
    PASS_REGULAR_EXPRESSION "${expect_regex}")
endfunction()

# "1" selects the streamed preparation and nothing else does.
vfsim_add_cli_stream_case(on 1 "scoringMode=scoring" ${vfsim_loop_fixture})
vfsim_add_cli_stream_case(on_carried 1 "scoringMode=scoring" ${vfsim_carried_fixture})
foreach(off_value 0 false no off TRUE)
  vfsim_add_cli_stream_case(off_${off_value} "${off_value}" "scoringMode=eager" ${vfsim_loop_fixture})
endforeach()
# An explicit results directory is a trace/export request and wins over the switch.
vfsim_add_cli_stream_case(refused_explicit_out_dir 1 "scoringStream=refused:explicit-out-dir"
                          ${vfsim_loop_fixture} --out_dir ${CMAKE_CURRENT_BINARY_DIR}/cli_refused_out)

add_test(NAME vfsim_cli_help_documents_switch COMMAND ${vfsim_cli} --help)
set_tests_properties(vfsim_cli_help_documents_switch PROPERTIES
  PASS_REGULAR_EXPRESSION "VFSIM_SCORING_STREAM=1")

# Deep loop-nesting regression for the streamed lifetime plan. Kept as its own
# target (not inside the foreach list above) so a concurrent stream patch can
# add its own test entry without sharing this line; both are independent
# append-only hunks at the end of the file.
add_executable(vfsim_deep_loop_stream_test deep_loop_stream_test.cpp)
target_link_libraries(vfsim_deep_loop_stream_test PRIVATE vfsim::native_core)
add_test(NAME vfsim_deep_loop_stream_test COMMAND vfsim_deep_loop_stream_test)

# Compacted row representation (CanonicalLoop::blockRepeat): the repeated row
# template must keep the flat per-row schedule on the eager and streamed routes,
# and unsupported shapes must be refused. Append-only for this target.
add_executable(vfsim_block_repeat_test block_repeat_test.cpp)
target_link_libraries(vfsim_block_repeat_test PRIVATE vfsim::native_core)
target_compile_definitions(vfsim_block_repeat_test PRIVATE
  VFSIM_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../VFtest/canonical/fixtures/block_repeat")
add_test(NAME vfsim_block_repeat_test COMMAND vfsim_block_repeat_test)
