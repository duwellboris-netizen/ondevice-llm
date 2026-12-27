/* Generated: stub WSI symbols for Mesa Turnip on Android.
 * Android has no Wayland/X11; these code paths never run, but the ICD is
 * linked with BIND_NOW so every undefined symbol must resolve at load. */
#define EXPORT __attribute__((visibility("default")))

EXPORT void turnip_wsi_stub_anchor(void) { }

EXPORT unsigned char wl_buffer_interface[64];
EXPORT unsigned char wl_callback_interface[64];
EXPORT unsigned char wl_fixes_interface[64];
EXPORT unsigned char wl_output_interface[64];
EXPORT unsigned char wl_registry_interface[64];
EXPORT unsigned char wl_shm_interface[64];
EXPORT unsigned char wl_shm_pool_interface[64];
EXPORT unsigned char wl_surface_interface[64];

EXPORT void * wl_array_add(void) { return 0; }
EXPORT void * wl_array_init(void) { return 0; }
EXPORT void * wl_array_release(void) { return 0; }
EXPORT void * wl_display_create_queue_with_name(void) { return 0; }
EXPORT void * wl_display_dispatch_queue(void) { return 0; }
EXPORT void * wl_display_dispatch_queue_pending(void) { return 0; }
EXPORT void * wl_display_dispatch_queue_timeout(void) { return 0; }
EXPORT void * wl_display_flush(void) { return 0; }
EXPORT void * wl_display_roundtrip_queue(void) { return 0; }
EXPORT void * wl_event_queue_destroy(void) { return 0; }
EXPORT void * wl_list_init(void) { return 0; }
EXPORT void * wl_list_insert(void) { return 0; }
EXPORT void * wl_list_remove(void) { return 0; }
EXPORT void * wl_proxy_add_listener(void) { return 0; }
EXPORT void * wl_proxy_create_wrapper(void) { return 0; }
EXPORT void * wl_proxy_destroy(void) { return 0; }
EXPORT void * wl_proxy_get_id(void) { return 0; }
EXPORT void * wl_proxy_get_version(void) { return 0; }
EXPORT void * wl_proxy_marshal_flags(void) { return 0; }
EXPORT void * wl_proxy_set_queue(void) { return 0; }
EXPORT void * wl_proxy_wrapper_destroy(void) { return 0; }
EXPORT void * xcb_change_property_checked(void) { return 0; }
EXPORT void * xcb_create_gc(void) { return 0; }
EXPORT void * xcb_delete_property_checked(void) { return 0; }
EXPORT void * xcb_depth_next(void) { return 0; }
EXPORT void * xcb_depth_visuals_iterator(void) { return 0; }
EXPORT void * xcb_discard_reply(void) { return 0; }
EXPORT void * xcb_dri3_fence_from_fd(void) { return 0; }
EXPORT void * xcb_dri3_free_syncobj(void) { return 0; }
EXPORT void * xcb_dri3_get_supported_modifiers(void) { return 0; }
EXPORT void * xcb_dri3_get_supported_modifiers_reply(void) { return 0; }
EXPORT void * xcb_dri3_get_supported_modifiers_screen_modifiers(void) { return 0; }
EXPORT void * xcb_dri3_get_supported_modifiers_window_modifiers(void) { return 0; }
EXPORT void * xcb_dri3_import_syncobj_checked(void) { return 0; }
EXPORT void * xcb_dri3_open(void) { return 0; }
EXPORT void * xcb_dri3_open_reply(void) { return 0; }
EXPORT void * xcb_dri3_open_reply_fds(void) { return 0; }
EXPORT void * xcb_dri3_pixmap_from_buffer_checked(void) { return 0; }
EXPORT void * xcb_dri3_pixmap_from_buffers_checked(void) { return 0; }
EXPORT void * xcb_dri3_query_version(void) { return 0; }
EXPORT void * xcb_dri3_query_version_reply(void) { return 0; }
EXPORT void * xcb_flush(void) { return 0; }
EXPORT void * xcb_free_pixmap(void) { return 0; }
EXPORT void * xcb_generate_id(void) { return 0; }
EXPORT void * xcb_get_geometry(void) { return 0; }
EXPORT void * xcb_get_geometry_reply(void) { return 0; }
EXPORT void * xcb_get_geometry_unchecked(void) { return 0; }
EXPORT void * xcb_get_maximum_request_length(void) { return 0; }
EXPORT void * xcb_get_setup(void) { return 0; }
EXPORT void * xcb_get_window_attributes(void) { return 0; }
EXPORT void * xcb_get_window_attributes_reply(void) { return 0; }
EXPORT void * xcb_intern_atom(void) { return 0; }
EXPORT void * xcb_intern_atom_reply(void) { return 0; }
EXPORT void * xcb_present_id(void) { return 0; }
EXPORT void * xcb_present_pixmap(void) { return 0; }
EXPORT void * xcb_present_pixmap_synced(void) { return 0; }
EXPORT void * xcb_present_query_capabilities(void) { return 0; }
EXPORT void * xcb_present_query_capabilities_reply(void) { return 0; }
EXPORT void * xcb_present_query_version(void) { return 0; }
EXPORT void * xcb_present_query_version_reply(void) { return 0; }
EXPORT void * xcb_present_select_input(void) { return 0; }
EXPORT void * xcb_present_select_input_checked(void) { return 0; }
EXPORT void * xcb_put_image(void) { return 0; }
EXPORT void * xcb_query_extension(void) { return 0; }
EXPORT void * xcb_query_extension_reply(void) { return 0; }
EXPORT void * xcb_query_tree(void) { return 0; }
EXPORT void * xcb_query_tree_reply(void) { return 0; }
EXPORT void * xcb_randr_create_lease(void) { return 0; }
EXPORT void * xcb_randr_create_lease_reply(void) { return 0; }
EXPORT void * xcb_randr_create_lease_reply_fds(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_outputs(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_outputs_length(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_possible(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_possible_length(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_reply(void) { return 0; }
EXPORT void * xcb_randr_get_crtc_info_unchecked(void) { return 0; }
EXPORT void * xcb_randr_get_output_info(void) { return 0; }
EXPORT void * xcb_randr_get_output_info_modes(void) { return 0; }
EXPORT void * xcb_randr_get_output_info_name(void) { return 0; }
EXPORT void * xcb_randr_get_output_info_reply(void) { return 0; }
EXPORT void * xcb_randr_get_output_property(void) { return 0; }
EXPORT void * xcb_randr_get_output_property_data(void) { return 0; }
EXPORT void * xcb_randr_get_output_property_reply(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_crtcs(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_crtcs(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_modes(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_modes_iterator(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_outputs(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_reply(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_current_unchecked(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_outputs(void) { return 0; }
EXPORT void * xcb_randr_get_screen_resources_reply(void) { return 0; }
EXPORT void * xcb_randr_mode_info_next(void) { return 0; }
EXPORT void * xcb_randr_query_version(void) { return 0; }
EXPORT void * xcb_randr_query_version_reply(void) { return 0; }
EXPORT void * xcb_randr_query_version_unchecked(void) { return 0; }
EXPORT void * xcb_register_for_special_xge(void) { return 0; }
EXPORT void * xcb_request_check(void) { return 0; }
EXPORT void * xcb_screen_allowed_depths_iterator(void) { return 0; }
EXPORT void * xcb_screen_next(void) { return 0; }
EXPORT void * xcb_setup_roots_iterator(void) { return 0; }
EXPORT void * xcb_shm_attach(void) { return 0; }
EXPORT void * xcb_shm_attach_checked(void) { return 0; }
EXPORT void * xcb_shm_create_pixmap_checked(void) { return 0; }
EXPORT void * xcb_shm_detach(void) { return 0; }
EXPORT void * xcb_shm_detach_checked(void) { return 0; }
EXPORT void * xcb_sync_destroy_fence(void) { return 0; }
EXPORT void * xcb_translate_coordinates_reply(void) { return 0; }
EXPORT void * xcb_translate_coordinates_unchecked(void) { return 0; }
EXPORT void * xcb_unregister_for_special_event(void) { return 0; }
EXPORT void * xcb_visualtype_next(void) { return 0; }
EXPORT void * xcb_wait_for_special_event(void) { return 0; }
EXPORT void * xcb_xfixes_create_region(void) { return 0; }
EXPORT void * xcb_xfixes_destroy_region(void) { return 0; }
EXPORT void * xcb_xfixes_query_version(void) { return 0; }
EXPORT void * xcb_xfixes_query_version_reply(void) { return 0; }
EXPORT void * xcb_xfixes_set_region(void) { return 0; }
EXPORT void * XGetXCBConnection(void) { return 0; }
EXPORT void * xshmfence_alloc_shm(void) { return 0; }
EXPORT void * xshmfence_map_shm(int fd, unsigned len) { (void)fd; (void)len; return 0; }
EXPORT int xshmfence_trigger(void * f) { (void)f; return 0; }
EXPORT int xshmfence_await(void * f) { (void)f; return 0; }
EXPORT int xshmfence_reset(void * f) { (void)f; return 0; }
EXPORT int xshmfence_unmap_shm(void * f) { (void)f; return 0; }
